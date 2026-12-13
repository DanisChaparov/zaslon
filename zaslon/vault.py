"""Reversible pseudonymisation.

Personal data is swapped for placeholders like [PHONE_1] before the prompt
leaves the perimeter; the model answers in terms of placeholders, and the
vault puts the real values back into the answer for the end user. The same
value always gets the same placeholder within one conversation.
"""
from __future__ import annotations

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

    def __len__(self) -> int:
        return len(self._by_token)


class StreamRestorer:
    """Restores placeholders in a streamed answer whose chunks may split a
    placeholder in half ("[PHO" + "NE_1]")."""

    MAX_TOKEN = 40

    def __init__(self, vault: Vault):
        self.vault = vault
        self.buf = ""

    def feed(self, chunk: str) -> str:
        self.buf += chunk
        cut = self.buf.rfind("[")
        if cut != -1 and "]" not in self.buf[cut:] and len(self.buf) - cut < self.MAX_TOKEN:
            ready, self.buf = self.buf[:cut], self.buf[cut:]
        else:
            ready, self.buf = self.buf, ""
        return self.vault.restore(ready)

    def flush(self) -> str:
        ready, self.buf = self.buf, ""
        return self.vault.restore(ready)
