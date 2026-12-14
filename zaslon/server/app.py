"""Zaslon gateway: an OpenAI-compatible proxy that sits between an application
and any LLM (OpenAI, GigaChat, YandexGPT, vLLM, Ollama ... anything that
speaks /v1/chat/completions).

    ZASLON_UPSTREAM_URL=https://api.openai.com/v1 zaslon serve

Environment:
  ZASLON_UPSTREAM_URL   upstream base URL; "mock" = built-in echo model for demos
  ZASLON_UPSTREAM_KEY   key for the upstream (else the client's Authorization is forwarded)
  ZASLON_API_KEYS       comma-separated keys clients must present to Zaslon (optional)
  ZASLON_POLICY         path to a YAML/JSON policy file
  ZASLON_AUDIT          path of the JSONL audit log (default: zaslon-audit.jsonl)
  ZASLON_MODEL          path of the classifier weights
  ZASLON_PLAY_MODEL     upstream model name used by the /play game
  ZASLON_PLAY_RPM       /play/ask requests per minute per client IP (default 20)
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections import Counter, deque
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..guard import Guard
from ..policy import Policy
from ..vault import StreamRestorer, Vault
from .play import make_router

VERSION = "0.1.0"
ROLE_PREFIXES = {"user", "tool", "function", "output"}


class ScanRequest(BaseModel):
    text: str
    role: str = "user"


class Stats:
    def __init__(self) -> None:
        self.started = time.time()
        self.counts: Counter = Counter()
        self.recent: deque = deque(maxlen=200)

    def record(self, event: dict) -> None:
        self.counts["requests"] += 1
        self.counts["blocked" if not event["allowed"] else "allowed"] += 1
        # chat reasons carry the message role ("tool:prompt_injection:0.98")
        kinds = {r.split(":")[1] if r.split(":")[0] in ROLE_PREFIXES else r.split(":")[0]
                 for r in event["reasons"]}
        for k in kinds:
            self.counts["reason:" + k] += 1
        self.recent.appendleft(event)


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # multimodal parts
        return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return ""


def _set_content(msg: dict, new_text: str) -> None:
    if isinstance(msg.get("content"), list):
        parts = [p for p in msg["content"] if not (isinstance(p, dict) and p.get("type") == "text")]
        msg["content"] = [{"type": "text", "text": new_text}] + parts
    else:
        msg["content"] = new_text


def create_app(guard: Guard | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    policy = Policy.load(os.environ.get("ZASLON_POLICY"))
    guard = guard or Guard(policy)
    upstream = os.environ.get("ZASLON_UPSTREAM_URL", "mock").rstrip("/")
    upstream_key = os.environ.get("ZASLON_UPSTREAM_KEY")
    api_keys = {k.strip() for k in os.environ.get("ZASLON_API_KEYS", "").split(",") if k.strip()}
    audit_path = Path(os.environ.get("ZASLON_AUDIT", "zaslon-audit.jsonl"))
    stats = Stats()
    client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=10.0), transport=transport)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        # load the classifier before the first request instead of during it
        await asyncio.to_thread(lambda: guard.injection)
        yield
        await client.aclose()

    app = FastAPI(title="Zaslon", version=VERSION, lifespan=lifespan)
    app.include_router(make_router(guard, client, upstream, upstream_key,
                                   os.environ.get("ZASLON_PLAY_MODEL", "gpt-4o-mini"),
                                   Path(os.environ.get("ZASLON_PLAY_LOG", "zaslon-play.jsonl")),
                                   int(os.environ.get("ZASLON_PLAY_RPM", "20"))))

    def audit(event: dict) -> None:
        stats.record(event)
        try:
            with audit_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        except OSError:
            pass

    def check_key(request: Request) -> None:
        if not api_keys:
            return
        auth = request.headers.get("x-zaslon-key") or ""
        if auth not in api_keys:
            raise HTTPException(401, "invalid Zaslon key (header X-Zaslon-Key)")

    @app.get("/health")
    async def health():
        return {"status": "ok", "version": VERSION, "upstream": "mock" if upstream == "mock" else "configured"}

    @app.post("/v1/scan")
    async def scan(req: ScanRequest, request: Request):
        check_key(request)
        v = await asyncio.to_thread(guard.scan_input, req.text, req.role)
        audit({"id": "scan-" + uuid.uuid4().hex[:12], "ts": time.time(), "kind": "scan", "allowed": v.allowed,
               "reasons": v.reasons, "score": v.injection_score, "latency_ms": v.latency_ms,
               "sha256": hashlib.sha256(req.text.encode()).hexdigest()[:16]})
        return v.to_dict()

    @app.get("/stats")
    async def get_stats(request: Request):
        check_key(request)
        return {"uptime_s": int(time.time() - stats.started), "counts": dict(stats.counts),
                "recent": list(stats.recent)[:50]}

    @app.get("/", response_class=HTMLResponse)
    async def dashboard():
        return (Path(__file__).parent / "dashboard.html").read_text(encoding="utf-8")

    @app.get("/play", response_class=HTMLResponse)
    async def play():
        return (Path(__file__).parent / "play.html").read_text(encoding="utf-8")

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        check_key(request)
        body = await request.json()
        req_id = "zs-" + uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        vault = Vault()
        reasons: list[str] = []
        max_score = 0.0
        system_prompt = "\n".join(_content_text(m.get("content")) for m in body.get("messages", [])
                                  if m.get("role") in ("system", "developer"))

        for msg in body.get("messages", []):
            role = msg.get("role", "user")
            text = _content_text(msg.get("content"))
            if not text or role in ("system", "developer", "assistant"):
                continue
            v = await asyncio.to_thread(guard.scan_input, text, role, vault)
            reasons += [f"{role}:{r}" for r in v.reasons]
            max_score = max(max_score, v.injection_score or 0.0)
            if not v.allowed:
                event = {"id": req_id, "ts": time.time(), "kind": "chat", "allowed": False, "reasons": reasons,
                         "score": round(max_score, 4), "stage": "input",
                         "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
                audit(event)
                return _blocked(body, req_id, policy.block_message, event)
            if v.text != text:
                _set_content(msg, v.text)

        stream = bool(body.get("stream"))
        if upstream == "mock":
            return await _mock(body, req_id, vault, guard, system_prompt, reasons, max_score, t0, audit, stream)

        headers = {"Content-Type": "application/json"}
        if upstream_key:
            headers["Authorization"] = f"Bearer {upstream_key}"
        elif request.headers.get("authorization"):
            headers["Authorization"] = request.headers["authorization"]
        url = upstream + "/chat/completions"

        if not stream:
            r = await client.post(url, json=body, headers=headers)
            if r.status_code >= 400:
                return JSONResponse(r.json() if r.headers.get("content-type", "").startswith("application/json")
                                    else {"error": r.text}, status_code=r.status_code)
            data = r.json()
            ok = True
            for ch in data.get("choices", []):
                msg = ch.get("message") or {}
                if isinstance(msg.get("content"), str):
                    ov = guard.check_output(msg["content"], vault, system_prompt)
                    reasons += [f"output:{x}" for x in ov.reasons]
                    if not ov.allowed:
                        ok = False
                        msg["content"] = policy.block_message
                        ch["finish_reason"] = "content_filter"
                    else:
                        msg["content"] = ov.text
            event = {"id": req_id, "ts": time.time(), "kind": "chat", "allowed": ok, "reasons": reasons,
                     "score": round(max_score, 4), "stage": "output" if not ok else "done",
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "pii_tokens": len(vault)}
            audit(event)
            data["zaslon"] = event
            return JSONResponse(data)

        async def relay():
            restorers: dict[int, StreamRestorer] = {}
            seen: dict[int, str] = {}
            blocked = False
            async with client.stream("POST", url, json=body, headers=headers) as r:
                async for line in r.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload)
                    except json.JSONDecodeError:
                        continue
                    for ch in chunk.get("choices", []):
                        idx = ch.get("index", 0)
                        delta = ch.get("delta") or {}
                        piece = delta.get("content")
                        if not isinstance(piece, str):
                            continue
                        seen[idx] = seen.get(idx, "") + piece
                        if system_prompt and guard._leaks(system_prompt, seen[idx]) \
                                and policy.output.system_prompt_leak == "block":
                            blocked = True
                        rs = restorers.setdefault(idx, StreamRestorer(vault))
                        delta["content"] = rs.feed(piece)
                    if blocked:
                        stop = {"id": chunk.get("id", req_id), "object": "chat.completion.chunk",
                                "model": chunk.get("model"), "choices": [{"index": 0, "delta": {},
                                                                          "finish_reason": "content_filter"}]}
                        yield f"data: {json.dumps(stop, ensure_ascii=False)}\n\n"
                        break
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            if not blocked:
                for idx, rs in restorers.items():
                    tail = rs.flush()
                    if tail:
                        extra = {"id": req_id, "object": "chat.completion.chunk",
                                 "choices": [{"index": idx, "delta": {"content": tail}, "finish_reason": None}]}
                        yield f"data: {json.dumps(extra, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
            audit({"id": req_id, "ts": time.time(), "kind": "chat", "allowed": not blocked,
                   "reasons": reasons + (["output:system_prompt_leak"] if blocked else []),
                   "score": round(max_score, 4), "stage": "stream",
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "pii_tokens": len(vault)})

        return StreamingResponse(relay(), media_type="text/event-stream")

    return app


def _blocked(body: dict, req_id: str, message: str, event: dict) -> JSONResponse:
    data = {
        "id": req_id, "object": "chat.completion", "created": int(time.time()),
        "model": body.get("model", "zaslon"),
        "choices": [{"index": 0, "message": {"role": "assistant", "content": message},
                     "finish_reason": "content_filter"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "zaslon": event,
    }
    if body.get("stream"):
        async def one():
            chunk = {"id": req_id, "object": "chat.completion.chunk", "model": data["model"],
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": message},
                                  "finish_reason": "content_filter"}]}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(one(), media_type="text/event-stream")
    return JSONResponse(data)


async def _mock(body, req_id, vault, guard, system_prompt, reasons, max_score, t0, audit, stream):
    """Echo model for demos: shows exactly what the upstream LLM would have
    received (PII already replaced by placeholders), then restores it."""
    last = next((_content_text(m.get("content")) for m in reversed(body.get("messages", []))
                 if m.get("role") == "user"), "")
    upstream_view = f"[mock LLM] I received: {last}"
    ov = guard.check_output(upstream_view, vault, system_prompt)
    event = {"id": req_id, "ts": time.time(), "kind": "chat", "allowed": True, "reasons": reasons,
             "score": round(max_score, 4), "stage": "mock",
             "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "pii_tokens": len(vault),
             "upstream_saw": upstream_view}
    audit(event)
    data = {"id": req_id, "object": "chat.completion", "created": int(time.time()),
            "model": body.get("model", "mock"),
            "choices": [{"index": 0, "message": {"role": "assistant", "content": ov.text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "zaslon": event}
    if stream:
        async def gen():
            chunk = {"id": req_id, "object": "chat.completion.chunk", "model": data["model"],
                     "choices": [{"index": 0, "delta": {"role": "assistant", "content": ov.text},
                                  "finish_reason": "stop"}]}
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse(data)


app = None  # created lazily by `zaslon serve` / uvicorn factory


def get_app() -> FastAPI:
    global app
    if app is None:
        app = create_app()
    return app
