"""Bugs found by running the gateway the way an application does (multi-turn, tools, streaming, failures)."""
import json

import httpx
import pytest
from fastapi.testclient import TestClient

from test_vault_guard import FakeInjection
from zaslon.guard import Guard
from zaslon.policy import Policy
from zaslon.server.app import create_app
from zaslon.vault import StreamFilter, Vault

PHONE = "+7 701 555 12 34"
KEY = "sk-proj-abcdefghijklmnopqrstuvwxyz1234567890ABCD"


@pytest.fixture
def call(monkeypatch, tmp_path):
    monkeypatch.setenv("ZASLON_UPSTREAM_URL", "http://up.test/v1")
    monkeypatch.setenv("ZASLON_AUDIT", str(tmp_path / "a.jsonl"))

    def _call(reply, messages, stream=False, policy=None, raw=None):
        seen = []

        def handler(request):
            seen.append(json.loads(request.content))
            if isinstance(reply, Exception):
                raise reply
            return reply
        guard = Guard(policy, injection_detector=FakeInjection())
        with TestClient(create_app(guard, httpx.MockTransport(handler)), raise_server_exceptions=False) as c:
            if raw is not None:
                return c.post("/v1/chat/completions", content=raw), seen
            return c.post("/v1/chat/completions", json={"messages": messages, "stream": stream}), seen
    return _call


def answer(**msg):
    return httpx.Response(200, json={"choices": [{"index": 0, "message": {"role": "assistant", **msg}}]})


def events(*deltas, finish=True):
    rows = [{"choices": [{"index": 0, "delta": d, "finish_reason": None}]} for d in deltas]
    if finish:
        rows.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
    return httpx.Response(200, text="".join(f"data: {json.dumps(r)}\n\n" for r in rows) + "data: [DONE]\n\n")


def read(resp):
    """Text up to finish_reason: what a real client shows."""
    text = args = ""
    for line in resp.text.splitlines():
        if line.startswith("data: {"):
            for ch in json.loads(line[6:]).get("choices", []):
                text += ch["delta"].get("content") or ""
                for t in ch["delta"].get("tool_calls") or []:
                    args += t["function"]["arguments"]
                if ch.get("finish_reason"):
                    return text, args, ch["finish_reason"]
    return text, args, None


HI = [{"role": "user", "content": "привет"}]


def test_history_and_system_do_not_leak_pii(call):
    r, seen = call(answer(content="Номер [PHONE_1]"), [
        {"role": "system", "content": f"Клиент: {PHONE}"},
        {"role": "user", "content": f"мой номер {PHONE}"},
        {"role": "assistant", "content": f"Записал {PHONE}", "tool_calls": [
            {"id": "1", "type": "function", "function": {"name": "save", "arguments": json.dumps({"p": PHONE, "n": 1})}}]},
        {"role": "user", "content": "какой номер?"}])
    assert "555 12 34" not in json.dumps(seen[0], ensure_ascii=False)
    args = seen[0]["messages"][2]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(args) == {"p": "[PHONE_1]", "n": 1}
    assert r.json()["choices"][0]["message"]["content"] == f"Номер {PHONE}"


def test_history_is_never_a_reason_to_block(call):
    p = Policy.model_validate({"pii": {"action": "block"}})
    r, seen = call(answer(content="ок"), [{"role": "system", "content": f"Горячая линия {PHONE}"}, *HI], policy=p)
    assert r.json()["zaslon"]["allowed"] and "555 12 34" not in json.dumps(seen[0])


def test_tool_arguments_get_real_values(call):
    tc = [{"id": "1", "type": "function", "function": {"name": "call", "arguments": '{"phone": "[PHONE_1]"}'}}]
    r, _ = call(answer(content=None, tool_calls=tc), [{"role": "user", "content": f"позвони {PHONE}"}])
    assert json.loads(r.json()["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"]) == {"phone": PHONE}


def test_streamed_tool_arguments_get_real_values(call):
    parts = ['{"phone": "[PHO', 'NE_1]"}']
    r, _ = call(events(*[{"tool_calls": [{"index": 0, "function": {"arguments": a}}]} for a in parts]),
                [{"role": "user", "content": f"позвони {PHONE}"}], stream=True)
    assert json.loads(read(r)[1]) == {"phone": PHONE}


def test_stream_hides_secret_split_between_chunks(call):
    r, _ = call(events({"content": "Ключ " + KEY[:12]}, {"content": KEY[12:]}, {"content": " готов"}), HI, stream=True)
    text, _, fin = read(r)
    assert text == "Ключ [OPENAI_KEY_1] готов" and fin == "stop"
    assert KEY[:12] not in r.text


def test_stream_can_block_on_secret(call):
    p = Policy.model_validate({"output": {"secrets": "block"}})
    r, _ = call(events({"content": "Ключ " + KEY}), HI, stream=True, policy=p)
    assert read(r)[2] == "content_filter" and KEY not in r.text


@pytest.mark.parametrize("finish", [True, False])
def test_stream_keeps_the_last_word(call, finish):
    r, _ = call(events({"content": "раз д"}, {"content": "ва\n\nтри"}, finish=finish), HI, stream=True)
    assert read(r)[0] == "раз два\n\nтри"


def test_last_text_in_the_finishing_chunk(call):
    row = {"choices": [{"index": 0, "delta": {"content": "раз два"}, "finish_reason": "stop"}]}
    r, _ = call(httpx.Response(200, text=f"data: {json.dumps(row)}\n\ndata: [DONE]\n\n"), HI, stream=True)
    assert read(r) == ("раз два", "", "stop")


@pytest.mark.parametrize("stream", [False, True])
def test_upstream_failures_are_reported(call, stream):
    r, _ = call(httpx.Response(401, json={"error": {"message": "bad key"}}), HI, stream=stream)
    assert r.status_code == 401 and r.json()["error"]["message"] == "bad key"
    r, _ = call(httpx.ConnectError("no route"), HI, stream=stream)
    assert r.status_code == 502 and "unreachable" in r.json()["error"]["message"]


@pytest.mark.parametrize("raw", ["{oops", "[]", '{"messages": "hi"}', '{"messages": ["hi"]}'])
def test_bad_request_is_400(call, raw):
    assert call(answer(content="x"), None, raw=raw)[0].status_code == 400


@pytest.mark.parametrize("text", [
    "обычный ответ, без секретов: 1 2 3", "токен это слово. token", 'password: "Qw7!zXp9#Lm2" и дальше',
    "-----BEGIN PRIVATE KEY-----\nabc def\nghi\n-----END PRIVATE KEY----- конец"])
def test_stream_filter_equals_whole_text_scan_at_any_split(text):
    g = Guard(injection_detector=FakeInjection())
    whole = Vault().redact(text, g.secrets.scan(text))
    for size in range(1, len(text) + 1):
        f = StreamFilter(Vault(), g.secrets)
        assert "".join(f.feed(text[i:i + size]) for i in range(0, len(text), size)) + f.flush() == whole


def test_missing_weights_message(tmp_path, capsys):
    from zaslon.cli import main
    assert main(["scan", "привет", "--model", str(tmp_path)]) == 1
    assert "zaslon download" in capsys.readouterr().err
