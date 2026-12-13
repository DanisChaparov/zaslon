"""Credential detector: API keys, tokens and private keys that must never reach
a third-party model or leave in a model's answer."""
from __future__ import annotations

import math
import re

from .pii import Finding

RULES = [
    ("OPENAI_KEY", r"sk-(?:proj-|svcacct-)?[A-Za-z0-9_-]{32,}"),
    ("ANTHROPIC_KEY", r"sk-ant-[A-Za-z0-9_-]{32,}"),
    ("AWS_ACCESS_KEY", r"(?<![A-Z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}(?![A-Z0-9])"),
    ("GITHUB_TOKEN", r"(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{60,})"),
    ("GOOGLE_API_KEY", r"AIza[0-9A-Za-z_-]{35}"),
    ("YANDEX_CLOUD_KEY", r"(?:AQVN[A-Za-z0-9_-]{35,}|t1\.[A-Za-z0-9_-]{60,}\.[A-Za-z0-9_-]{40,})"),
    ("SLACK_TOKEN", r"xox[abprs]-[A-Za-z0-9-]{10,}"),
    ("STRIPE_KEY", r"(?:sk|rk)_live_[A-Za-z0-9]{20,}"),
    ("TELEGRAM_BOT_TOKEN", r"(?<!\d)\d{8,10}:AA[A-Za-z0-9_-]{33}"),
    ("JWT", r"eyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"),
    ("PRIVATE_KEY", r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY(?: BLOCK)?-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY(?: BLOCK)?-----"),
    ("CONNECTION_STRING", r"(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|amqp)://[^\s:@/]+:[^\s@/]+@[^\s]+"),
]
_COMPILED = [(k, re.compile(r)) for k, r in RULES]

# `password = "..."`, `пароль: ...`, `api_key=...` with a high-entropy value
_ASSIGN = re.compile(
    r"(?i)(?:password|passwd|pwd|secret|api[_-]?key|token|пароль|құпия сөз)\s*[:=]\s*[\"']?([^\s\"',;]{8,})")


def _entropy(s: str) -> float:
    counts = {c: s.count(c) for c in set(s)}
    return -sum(n / len(s) * math.log2(n / len(s)) for n in counts.values())


class SecretsDetector:
    def scan(self, text: str) -> list[Finding]:
        out: list[Finding] = []
        taken: list[tuple[int, int]] = []
        for kind, rx in _COMPILED:
            for m in rx.finditer(text):
                s, e = m.span()
                if any(s < te and e > ts for ts, te in taken):
                    continue
                out.append(Finding(kind, s, e, m.group()))
                taken.append((s, e))
        for m in _ASSIGN.finditer(text):
            s, e = m.span(1)
            if any(s < te and e > ts for ts, te in taken):
                continue
            if _entropy(m.group(1)) >= 3.0:
                out.append(Finding("PASSWORD", s, e, m.group(1)))
                taken.append((s, e))
        return sorted(out, key=lambda f: f.start)
