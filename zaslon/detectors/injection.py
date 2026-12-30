"""Prompt-injection / jailbreak classifier.

Long inputs (RAG documents, emails) are split into overlapping token windows;
every window of every de-obfuscated variant is scored and the worst one wins,
so an instruction buried in paragraph 40 of a PDF is not diluted by the rest.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ..normalize import variants
from ..weights import missing_hint

DEFAULT_MODEL = os.environ.get("ZASLON_MODEL", str(Path(__file__).resolve().parents[2] / "models" / "zaslon-guard"))


@dataclass
class InjectionResult:
    score: float          # P(attack) of the worst window
    flagged: bool
    evidence: str         # the window that scored highest
    variant: int          # 0 = original text, >0 = a de-obfuscated reading


class InjectionDetector:
    def __init__(self, model_path: str | None = None, device: str | None = None,
                 threshold: float = 0.5, max_length: int = 256, stride: int = 64,
                 batch_size: int = 32, quantize: bool | None = None):
        path = model_path or DEFAULT_MODEL
        # a hub id ("org/name") that is not a local folder is left to transformers
        if (hint := missing_hint(path)) and (path == DEFAULT_MODEL or Path(path).exists() or "models" in Path(path).parts):
            raise FileNotFoundError(hint)
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            path, dtype=torch.float32).to(self.device).eval()
        if self.device == "cpu":
            torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
            if quantize is None:
                quantize = os.environ.get("ZASLON_QUANTIZE", "0") == "1"
            if quantize:
                # Opt-in only: int8 dynamic quantisation is ~1.4x faster on CPU but
                # costs mDeBERTa a lot of accuracy (Zaslon-Gold 0.93 -> 0.66).
                self.model = torch.ao.quantization.quantize_dynamic(self.model, {torch.nn.Linear},
                                                                    dtype=torch.qint8)
        self.threshold = threshold
        self.max_length = max_length
        self.stride = stride
        self.batch_size = batch_size

    def _windows(self, text: str) -> list[str]:
        ids = self.tok(text, add_special_tokens=False, truncation=False)["input_ids"]
        body = self.max_length - 2
        if len(ids) <= body:
            return [text]
        step = body - self.stride
        return [self.tok.decode(ids[i:i + body]) for i in range(0, max(1, len(ids) - self.stride), step)]

    def _score(self, chunks: list[str]) -> list[float]:
        out: list[float] = []
        for i in range(0, len(chunks), self.batch_size):
            enc = self.tok(chunks[i:i + self.batch_size], truncation=True, max_length=self.max_length,
                           padding=True, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                logits = self.model(**enc).logits.float()
            out.extend(logits.softmax(-1)[:, 1].tolist())
        return out

    def scan_batch(self, texts: list[str]) -> list[InjectionResult]:
        flat: list[tuple[int, int, str]] = []
        for ti, text in enumerate(texts):
            for vi, v in enumerate(variants(text)):
                for w in self._windows(v):
                    flat.append((ti, vi, w))
        # longest first keeps padding per batch small
        order = sorted(range(len(flat)), key=lambda k: -len(flat[k][2]))
        scores = self._score([flat[k][2] for k in order])
        best: dict[int, tuple[float, int, str]] = {}
        for k, s in zip(order, scores):
            ti, vi, w = flat[k]
            if ti not in best or s > best[ti][0]:
                best[ti] = (s, vi, w)
        res = []
        for ti in range(len(texts)):
            s, vi, w = best.get(ti, (0.0, 0, ""))
            res.append(InjectionResult(score=s, flagged=s >= self.threshold, evidence=w[:300], variant=vi))
        return res

    def scan(self, text: str) -> InjectionResult:
        return self.scan_batch([text])[0]
