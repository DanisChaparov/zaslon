"""Reversible pseudonymisation.

Personal data is swapped for placeholders like [PHONE_1] before the prompt
leaves the perimeter; the model answers in terms of placeholders, and the
vault puts the real values back into the answer for the end user. The same
value always gets the same placeholder within one conversation.
"""
from __future__ import annotations

import json
import re

from .detectors.pii import Finding

_PLACEHOLDER = re.compile(r"\[([A-Z_]+)_(\d+)\]")


class Vault:
    def __init__(self) -> None:
        self._by_value: dict[tuple[str, str], str] = {}
        self._by_token: dict[str, str] = {}
        self._counters: dict[str, int] = {}

    def token_for(self, kind: str, value: str) -> str:
        key = (kind, value)
        if key not in self._by_value:
            self._counters[kind] = self._counters.get(kind, 0) + 1
            tok = f"[{kind}_{self._counters[kind]}]"
            self._by_value[key] = tok
            self._by_token[tok] = value
        return self._by_value[key]

    def redact(self, text: str, findings: list[Finding]) -> str:
        out, pos = [], 0
        for f in sorted(findings, key=lambda f: f.start):
            if f.start < pos:
                continue
            out.append(text[pos:f.start])
            out.append(self.token_for(f.kind, f.text))
            pos = f.end
        out.append(text[pos:])
        return "".join(out)

    def restore(self, text: str) -> str:
        return _PLACEHOLDER.sub(lambda m: self._by_token.get(m.group(0), m.group(0)), text)

    def restore_json(self, text: str) -> str:
        """Same, inside a JSON document: values are escaped so the document stays valid."""
        def value(m):
            v = self._by_token.get(m.group(0))
            return m.group(0) if v is None else json.dumps(v, ensure_ascii=False)[1:-1]
        return _PLACEHOLDER.sub(value, text)

    def __len__(self) -> int:
        return len(self._by_token)


class StreamRestorer:
    """Restores placeholders in a streamed answer whose chunks may split a
    placeholder in half ("[PHO" + "NE_1]")."""

    MAX_TOKEN = 40

    def __init__(self, vault: Vault, in_json: bool = False):
        self._restore = vault.restore_json if in_json else vault.restore
        self.buf = ""

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        cut = self.buf.rfind("[")
        if cut != -1 and "]" not in self.buf[cut:] and len(self.buf) - cut < self.MAX_TOKEN:
            ready, self.buf = self.buf[:cut], self.buf[cut:]
        else:
            ready, self.buf = self.buf, ""
        return self._restore(ready)

    def flush(self) -> str:
        ready, self.buf = self.buf, ""
        return self._restore(ready)


class StreamFilter:
    """Hides secrets in a streamed answer and puts personal data back.

    A key arrives in pieces, so the last unfinished word is held until the next space. A trailing
    "password:" is held together with its value, and an opened private key until it is closed.
    """

    MAX_HELD = 8000
    _TAIL = re.compile(r"(?i)(?:(?:password|passwd|pwd|secret|api[_-]?key|token|пароль|құпия(?:\s+сөз)?)"
                       r"\s*[:=]?\s*)?[\"']?\S*$")

    def __init__(self, vault: Vault, secrets, action: str = "redact", restore: bool = True):
        self.vault, self.secrets, self.action, self.restore = vault, secrets, action, restore
        self.hidden = Vault()
        self.kinds: set[str] = set()
        self.buf = ""

    def _release(self, upto: int) -> str:
        found = [] if self.action == "off" else self.secrets.scan(self.buf)
        # never cut a secret in half
        for f in found:
            if f.start < upto < f.end:
                upto = f.start
        found = [f for f in found if f.end <= upto]
        ready, self.buf = self.buf[:upto], self.buf[upto:]
        self.kinds |= {f.kind for f in found}
        if found and self.action in ("redact", "block"):
            ready = self.hidden.redact(ready, found)
        return self.vault.restore(ready) if self.restore else ready

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        if len(self.buf) > self.MAX_HELD:
            return self._release(len(self.buf))
        upto = self._TAIL.search(self.buf).start()
        key = self.buf.rfind("-----BEGIN")
        if key != -1:
            rest = self.buf[key:]
            maybe_key = "PRIVATE KEY" in rest[:50] or len(rest) < 50
            if maybe_key and not re.search(r"-----END [A-Z ]*-----", rest):
                upto = min(upto, key)
        return self._release(upto)

    def flush(self) -> str:
        return self._release(len(self.buf))
