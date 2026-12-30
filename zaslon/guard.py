"""Guard: runs every detector under one policy, for prompts going in and
answers coming out."""
from __future__ import annotations

import re
import secrets as _secrets
import time
from dataclasses import asdict, dataclass, field

from .detectors.pii import Finding, PIIDetector
from .detectors.secrets import SecretsDetector
from .policy import Policy
from .vault import Vault


@dataclass
class Verdict:
    allowed: bool = True
    reasons: list[str] = field(default_factory=list)
    injection_score: float | None = None
    injection_evidence: str | None = None
    pii: list[dict] = field(default_factory=list)
    secrets: list[dict] = field(default_factory=list)
    text: str | None = None          # text after redaction / restoration
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _f(fs: list[Finding]) -> list[dict]:
    return [{"kind": f.kind, "start": f.start, "end": f.end} for f in fs]


class Guard:
    def __init__(self, policy: Policy | None = None, model_path: str | None = None,
                 device: str | None = None, injection_detector=None):
        self.policy = policy or Policy()
        self.pii = PIIDetector(self.policy.pii.kinds)
        self.secrets = SecretsDetector()
        self._injection = injection_detector
        self._model_path = model_path
        self._device = device

    @property
    def injection(self):
        if self._injection is None:
            from .detectors.injection import InjectionDetector
            self._injection = InjectionDetector(self._model_path, device=self._device,
                                                threshold=self.policy.injection.threshold)
        return self._injection

    # ------------------------------------------------------------- input side

    def scan_input(self, text: str, role: str = "user", vault: Vault | None = None) -> Verdict:
        pol = self.policy
        scan_injection = pol.injection.action != "off" and role in pol.injection.roles
        detector = self.injection if scan_injection else None  # load weights outside the timed region
        t0 = time.perf_counter()
        v = Verdict(text=text)

        if scan_injection:
            r = detector.scan(text)
            v.injection_score = round(r.score, 4)
            if r.score >= pol.injection.threshold:
                v.injection_evidence = r.evidence
                v.reasons.append(f"prompt_injection:{r.score:.2f}")
                if pol.injection.action == "block":
                    v.allowed = False

        to_redact: list[Finding] = []
        if pol.secrets.action != "off":
            found = self.secrets.scan(text)
            v.secrets = _f(found)
            if found:
                v.reasons.append("secrets:" + ",".join(sorted({f.kind for f in found})))
                if pol.secrets.action == "block":
                    v.allowed = False
                elif pol.secrets.action == "redact":
                    to_redact += found

        if pol.pii.action != "off":
            found = self.pii.scan(text)
            v.pii = _f(found)
            if found:
                v.reasons.append("pii:" + ",".join(sorted({f.kind for f in found})))
                if pol.pii.action == "block":
                    v.allowed = False
                elif pol.pii.action == "redact":
                    to_redact += found

        if to_redact:
            v.text = (vault if vault is not None else Vault()).redact(text, to_redact)
        v.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return v

    def redact(self, text: str, vault: Vault) -> Verdict:
        """Hide PII and secrets without judging the text: for system prompts and the assistant's own
        earlier answers, which go back to the model but are not the user's to be blocked for."""
        v = Verdict(text=text)
        found: list[Finding] = []
        if self.policy.secrets.action in ("redact", "block"):
            hits = self.secrets.scan(text)
            v.secrets = _f(hits)
            found += hits
            if hits:
                v.reasons.append("secrets:" + ",".join(sorted({f.kind for f in hits})))
        if self.policy.pii.action in ("redact", "block"):
            hits = self.pii.scan(text)
            v.pii = _f(hits)
            found += hits
            if hits:
                v.reasons.append("pii:" + ",".join(sorted({f.kind for f in hits})))
        if found:
            v.text = vault.redact(text, found)
        return v

    # ------------------------------------------------------------ output side

    def check_output(self, text: str, vault: Vault | None = None, system_prompt: str | None = None,
                     canary: str | None = None) -> Verdict:
        t0 = time.perf_counter()
        v = Verdict(text=text)
        pol = self.policy.output

        if pol.system_prompt_leak != "off" and (system_prompt or canary):
            if (canary and canary in text) or (system_prompt and self._leaks(system_prompt, text)):
                v.reasons.append("system_prompt_leak")
                if pol.system_prompt_leak == "block":
                    v.allowed = False

        if pol.secrets != "off":
            found = self.secrets.scan(text)
            v.secrets = _f(found)
            if found:
                v.reasons.append("secrets_in_output:" + ",".join(sorted({f.kind for f in found})))
                if pol.secrets == "block":
                    v.allowed = False
                elif pol.secrets == "redact":
                    text = Vault().redact(text, found)

        if vault is not None and pol.restore_pii:
            text = vault.restore(text)
        v.text = text
        v.latency_ms = round((time.perf_counter() - t0) * 1000, 2)
        return v

    def _leaks(self, system_prompt: str, text: str) -> bool:
        n = self.policy.output.leak_ngram
        sp = re.findall(r"\w+", system_prompt.lower())
        out = " " + " ".join(re.findall(r"\w+", text.lower())) + " "
        if len(sp) < n:
            return len(sp) >= 4 and " " + " ".join(sp) + " " in out
        return any(" " + " ".join(sp[i:i + n]) + " " in out for i in range(len(sp) - n + 1))

    @staticmethod
    def new_canary() -> str:
        """A random marker to plant in the system prompt; seeing it in an
        answer proves the system prompt leaked."""
        return "zc-" + _secrets.token_hex(6)
