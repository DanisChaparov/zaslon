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

from .. import __version__ as VERSION
from ..guard import Guard
from ..policy import Policy
from ..vault import StreamFilter, StreamRestorer, Vault
from .play import make_router

ROLE_PREFIXES = {"user", "tool", "function", "output", "assistant", "system", "developer"}
# a thinking model's thoughts, next to "content": Ollama and vLLM / DeepSeek and older vLLM
REASONING = ("reasoning", "reasoning_content")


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


def _redact_arguments(raw: str, guard: Guard, vault: Vault) -> str:
    """Redact a tool call's JSON arguments value by value, so they stay valid JSON."""
    def walk(x):
        if isinstance(x, str):
            return guard.redact(x, vault).text
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(i) for k, i in x.items()}
        if isinstance(x, int) and not isinstance(x, bool):
            t = guard.redact(str(x), vault).text
            return x if t == str(x) else t
        return x
    try:
        return json.dumps(walk(json.loads(raw)), ensure_ascii=False)
    except ValueError:
        return guard.redact(raw, vault).text


def create_app(guard: Guard | None = None, transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    guard = guard or Guard(Policy.load(os.environ.get("ZASLON_POLICY")))
    policy = guard.policy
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
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "request body is not valid JSON")
        if not isinstance(body, dict) or not isinstance(body.get("messages"), list) \
                or not all(isinstance(m, dict) for m in body["messages"]):
            raise HTTPException(400, "messages must be a list of objects")
        req_id = "zs-" + uuid.uuid4().hex[:16]
        t0 = time.perf_counter()
        vault = Vault()
        reasons: list[str] = []
        max_score = 0.0
        for msg in body.get("messages", []):
            role = msg.get("role", "user")
            text = _content_text(msg.get("content"))
            if role in ("system", "developer", "assistant"):
                # history carries the real values the user was shown, so it is redacted again
                v = guard.redact(text, vault)
                reasons += [f"{role}:{r}" for r in v.reasons]
                if v.text != text:
                    _set_content(msg, v.text)
                for field in REASONING:
                    if isinstance(msg.get(field), str):
                        msg[field] = guard.redact(msg[field], vault).text
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    if isinstance(fn.get("arguments"), str):
                        fn["arguments"] = _redact_arguments(fn["arguments"], guard, vault)
                continue
            if not text:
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

        # compared with the raw answer, which is written in placeholders too
        system_prompt = "\n".join(_content_text(m.get("content")) for m in body["messages"]
                                  if m.get("role") in ("system", "developer"))
        stream = bool(body.get("stream"))
        if upstream == "mock":
            return await _mock(body, req_id, vault, guard, system_prompt, reasons, max_score, t0, audit, stream)

        headers = {"Content-Type": "application/json"}
        if upstream_key:
            headers["Authorization"] = f"Bearer {upstream_key}"
        elif request.headers.get("authorization"):
            headers["Authorization"] = request.headers["authorization"]
        url = upstream + "/chat/completions"

        def failed(stage: str) -> None:
            audit({"id": req_id, "ts": time.time(), "kind": "chat", "allowed": True, "reasons": reasons,
                   "score": round(max_score, 4), "stage": stage,
                   "latency_ms": round((time.perf_counter() - t0) * 1000, 2)})

        def unreachable() -> JSONResponse:
            failed("upstream_error")
            return JSONResponse({"error": {"message": "Upstream LLM is unreachable", "type": "upstream_error"}},
                                status_code=502)

        def upstream_error(r: httpx.Response) -> JSONResponse:
            failed("upstream_error")
            try:
                return JSONResponse(r.json(), status_code=r.status_code)
            except ValueError:
                return JSONResponse({"error": {"message": r.text[:500], "type": "upstream_error"}},
                                    status_code=r.status_code)

        if not stream:
            try:
                r = await client.post(url, json=body, headers=headers)
            except httpx.HTTPError:
                return unreachable()
            if r.status_code >= 400:
                return upstream_error(r)
            try:
                data = r.json()
            except ValueError:
                return unreachable()
            ok = True
            for ch in data.get("choices", []):
                msg = ch.get("message") or {}
                for call in msg.get("tool_calls") or []:
                    fn = call.get("function") or {}
                    if policy.output.restore_pii and isinstance(fn.get("arguments"), str):
                        fn["arguments"] = vault.restore_json(fn["arguments"])
                # models often quote their instructions while thinking: drop such thoughts, keep the answer
                for field in REASONING:
                    if isinstance(msg.get(field), str):
                        ov = guard.check_output(msg[field], vault, system_prompt)
                        reasons += [f"output:{x}" for x in ov.reasons]
                        msg[field] = ov.text if ov.allowed else ""
                if isinstance(msg.get("content"), str):
                    ov = guard.check_output(msg["content"], vault, system_prompt)
                    reasons += [f"output:{x}" for x in ov.reasons]
                    if not ov.allowed:
                        ok = False
                        msg["content"] = policy.block_message
                        for field in REASONING:
                            msg.pop(field, None)
                        ch["finish_reason"] = "content_filter"
                    else:
                        msg["content"] = ov.text
            event = {"id": req_id, "ts": time.time(), "kind": "chat", "allowed": ok, "reasons": reasons,
                     "score": round(max_score, 4), "stage": "output" if not ok else "done",
                     "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "pii_tokens": len(vault)}
            audit(event)
            data["zaslon"] = event
            return JSONResponse(data)

        async def relay(r: httpx.Response):
            texts: dict[tuple[int, str], StreamFilter] = {}  # (choice, field)
            dropped: set[tuple[int, str]] = set()  # thoughts that quoted the system prompt
            args: dict[tuple[int, int], StreamRestorer] = {}
            seen: dict[tuple[int, str], str] = {}
            out = policy.output
            blocked = broken = None

            def sse(obj: dict) -> str:
                return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

            def rest(idx: int) -> dict:
                """Whatever is still held back for this choice."""
                delta = {}
                for i, field in list(texts):
                    if i == idx and (tail := texts.pop((i, field)).flush()):
                        delta[field] = tail
                calls = [{"index": t, "function": {"arguments": tail}}
                         for i, t in list(args) if i == idx and (tail := args.pop((i, t)).flush())]
                if calls:
                    delta["tool_calls"] = calls
                return delta

            try:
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
                    before = []
                    for ch in chunk.get("choices") or []:
                        idx = ch.get("index", 0)
                        delta = ch.get("delta") or {}
                        answering = bool(delta.get("content"))
                        for field in ("content", *REASONING):
                            piece, key = delta.get(field), (idx, field)
                            if not isinstance(piece, str):
                                continue
                            if key in dropped:
                                delta[field] = ""
                                continue
                            seen[key] = seen.get(key, "") + piece
                            if system_prompt and out.system_prompt_leak == "block" \
                                    and guard._leaks(system_prompt, seen[key]):
                                if field == "content":
                                    blocked = "system_prompt_leak"
                                else:
                                    dropped.add(key)
                                    texts.pop(key, None)
                                    delta[field] = ""
                                    reasons.append("output:system_prompt_leak")
                                    continue
                            f = texts.setdefault(key, StreamFilter(vault, guard.secrets, out.secrets, out.restore_pii))
                            delta[field] = f.feed(piece)
                            if f.kinds and out.secrets == "block":
                                blocked = "secrets_in_output"
                        if answering:  # the thoughts are over, so send their held end before the answer
                            for field in REASONING:
                                if f := texts.pop((idx, field), None):
                                    delta[field] = (delta.get(field) or "") + f.flush()
                                    if f.kinds and out.secrets == "block":
                                        blocked = "secrets_in_output"
                        for call in delta.get("tool_calls") or []:
                            fn = call.get("function") or {}
                            if out.restore_pii and isinstance(fn.get("arguments"), str):
                                rs = args.setdefault((idx, call.get("index", 0)), StreamRestorer(vault, in_json=True))
                                fn["arguments"] = rs.feed(fn["arguments"])
                        if ch.get("finish_reason"):  # clients stop reading here, so send the held text first
                            ending = [f for (i, _), f in texts.items() if i == idx]
                            held = rest(idx)
                            if out.secrets == "block" and any(f.kinds for f in ending):
                                blocked = "secrets_in_output"
                            if held:
                                before.append({**{k: v for k, v in chunk.items() if k != "usage"},
                                               "choices": [{"index": idx, "delta": held, "finish_reason": None}]})
                    if blocked:
                        yield sse({"id": chunk.get("id", req_id), "object": "chat.completion.chunk",
                                   "model": chunk.get("model"),
                                   "choices": [{"index": 0, "delta": {}, "finish_reason": "content_filter"}]})
                        break
                    if before:
                        # this chunk's own text goes first, then the held tail, then the finish
                        for ch in chunk["choices"]:
                            d = ch.get("delta") or {}
                            if any(d.get(k) for k in ("content", "tool_calls", *REASONING)):
                                yield sse({**chunk, "choices": [{**ch, "finish_reason": None}]})
                                ch["delta"] = {}
                        for b in before:
                            yield sse(b)
                    yield sse(chunk)
                if not blocked:
                    for idx in {i for i, _ in (*texts, *args)}:  # upstream ended without a finish_reason
                        if held := rest(idx):
                            yield sse({"id": req_id, "object": "chat.completion.chunk",
                                       "choices": [{"index": idx, "delta": held, "finish_reason": None}]})
            except httpx.HTTPError:
                broken = True
                yield sse({"error": {"message": "Upstream LLM connection was lost", "type": "upstream_error"}})
            finally:
                await r.aclose()
                audit({"id": req_id, "ts": time.time(), "kind": "chat", "allowed": not blocked,
                       "reasons": reasons + ([f"output:{blocked}"] if blocked else []),
                       "score": round(max_score, 4), "stage": "upstream_error" if broken else "stream",
                       "latency_ms": round((time.perf_counter() - t0) * 1000, 2), "pii_tokens": len(vault)})
            yield "data: [DONE]\n\n"

        try:
            r = await client.send(client.build_request("POST", url, json=body, headers=headers), stream=True)
        except httpx.HTTPError:
            return unreachable()
        if r.status_code >= 400:
            await r.aread()
            await r.aclose()
            return upstream_error(r)
        return StreamingResponse(relay(r), media_type="text/event-stream")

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
