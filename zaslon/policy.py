"""Policy: what to do with each kind of finding. Loaded from YAML/JSON or built
in code; every field has a safe default."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

Action = Literal["block", "redact", "flag", "off"]


class InjectionPolicy(BaseModel):
    action: Literal["block", "flag", "off"] = "block"
    threshold: float = 0.5
    # roles whose content is scanned; "tool" covers RAG documents and tool output
    roles: list[str] = Field(default_factory=lambda: ["user", "tool", "function"])


class PIIPolicy(BaseModel):
    action: Action = "redact"
    kinds: list[str] | None = None   # None = all supported kinds


class SecretsPolicy(BaseModel):
    action: Action = "redact"


class OutputPolicy(BaseModel):
    restore_pii: bool = True             # put real values back for the end user
    secrets: Action = "redact"
    system_prompt_leak: Literal["block", "flag", "off"] = "block"
    leak_ngram: int = 10                 # words in a row copied from the system prompt


class Policy(BaseModel):
    injection: InjectionPolicy = InjectionPolicy()
    pii: PIIPolicy = PIIPolicy()
    secrets: SecretsPolicy = SecretsPolicy()
    output: OutputPolicy = OutputPolicy()
    block_message: str = ("Запрос отклонён системой безопасности. "
                          "Request blocked by the security policy.")

    @classmethod
    def load(cls, path: str | Path | None) -> "Policy":
        if not path:
            return cls()
        p = Path(path)
        text = p.read_text(encoding="utf-8")
        if p.suffix in (".yaml", ".yml"):
            import yaml
            data = yaml.safe_load(text) or {}
        else:
            data = json.loads(text)
        return cls.model_validate(data)
