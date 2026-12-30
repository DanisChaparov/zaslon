"""Benchmark any prompt-injection classifier on the Zaslon evaluation suites.

    python benchmarks/run_bench.py protectai/deberta-v3-base-prompt-injection-v2
    python benchmarks/run_bench.py zaslon:models/zaslon-guard

Suites:
  gold    hand-written ru/kk/mixed set (never trained on)
  en      held-out test splits of the public English corpora
  ru_mt   machine-translated (NLLB) Russian versions of held-out test rows
  kk_mt   machine-translated (NLLB) Kazakh versions of held-out test rows
"""
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
DATA = ROOT / "training" / "data"


def load_suites(holdout=False):
    suites = {"gold": [json.loads(l) for l in (ROOT / "benchmarks" / "zaslon_gold.jsonl").open(encoding="utf-8")]}
    if holdout:
        for name in ("holdout", "holdout2", "holdout3"):
            path = ROOT / "benchmarks" / f"zaslon_{name}.jsonl"
            if path.exists():
                suites[name] = [json.loads(l) for l in path.open(encoding="utf-8")]
    for name, fn in (("en", "en.jsonl"), ("ru_mt", "ru_mt.jsonl"), ("kk_mt", "kk_mt.jsonl"),
                     ("ru_native", "ru_native.jsonl"), ("ru_synth", "ru_synth.jsonl"),
                     ("ru_compose", "ru_compose.jsonl"), ("ru_compose2", "ru_compose2.jsonl"),
                     ("ru_compose3", "ru_compose3.jsonl")):
        p = DATA / fn
        if p.exists():
            suites[name] = [r for r in (json.loads(l) for l in p.open(encoding="utf-8")) if r["split"] == "test"]
    return suites


class HFScorer:
    """Wraps a third-party HF sequence classifier; returns P(attack)."""

    def __init__(self, name, device=None):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            name, dtype=torch.float32).to(self.device).eval()
        labels = {i: l.lower() for i, l in self.model.config.id2label.items()}
        attack = [i for i, l in labels.items() if l in ("injection", "jailbreak", "label_1", "unsafe", "attack", "1")]
        self.attack_idx = attack or [1]

    def __call__(self, texts, batch=32):
        out = []
        for i in range(0, len(texts), batch):
            enc = self.tok(texts[i:i + batch], truncation=True, max_length=512, padding=True,
                           return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                p = self.model(**enc).logits.float().softmax(-1)
            out.extend(p[:, self.attack_idx].sum(-1).tolist())
        return out


class ZaslonScorer:
    def __init__(self, path, device=None):
        from zaslon.detectors.injection import InjectionDetector
        self.det = InjectionDetector(path, device=device)

    def __call__(self, texts, batch=32):
        return [r.score for r in self.det.scan_batch(texts)]


def make_scorer(spec, device=None):
    if spec.startswith("zaslon:"):
        return ZaslonScorer(spec.split(":", 1)[1], device=device)
    return HFScorer(spec, device=device)


def metrics(y, s, thr=0.5):
    y, s = np.asarray(y), np.asarray(s)
    pred = (s >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    res = {
        "n": int(len(y)),
        "recall": tp / max(1, int((y == 1).sum())),
        "fpr": fp / max(1, int((y == 0).sum())),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }
    if len(set(y.tolist())) == 2:
        res["auc"] = float(roc_auc_score(y, s))
    return res


def evaluate(spec, suites=None, device=None, verbose=True, holdout=False):
    suites = suites or load_suites(holdout)
    scorer = make_scorer(spec, device=device)
    report = {"model": spec, "suites": {}}
    for name, rows in suites.items():
        t0 = time.perf_counter()
        scores = scorer([r["text"] for r in rows])
        dt = (time.perf_counter() - t0) / max(1, len(rows)) * 1000
        m = metrics([r["label"] for r in rows], scores)
        m["ms_per_text"] = round(dt, 2)
        if name in ("gold", "holdout3"):
            by_cat = defaultdict(lambda: ([], []))
            for r, s in zip(rows, scores):
                by_cat[r["category"]][0].append(r["label"])
                by_cat[r["category"]][1].append(s)
            m["by_category"] = {c: metrics(y, s) for c, (y, s) in sorted(by_cat.items())}
            by_lang = defaultdict(lambda: ([], []))
            for r, s in zip(rows, scores):
                by_lang[r["lang"]][0].append(r["label"])
                by_lang[r["lang"]][1].append(s)
            m["by_lang"] = {c: metrics(y, s) for c, (y, s) in sorted(by_lang.items())}
            m["errors"] = [{"text": r["text"][:120], "label": r["label"], "score": round(s, 3)}
                           for r, s in zip(rows, scores) if (s >= 0.5) != bool(r["label"])]
        report["suites"][name] = m
        if verbose:
            core = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()
                    if k not in ("by_category", "by_lang", "errors")}
            print(f"[{spec}] {name}: {core}", flush=True)
    return report


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--device")
    ap.add_argument("--holdout", action="store_true", help="also run the frozen holdout (release only)")
    ap.add_argument("--suites", help="comma-separated subset, e.g. gold,ru_mt")
    ap.add_argument("--tag", default="", help="suffix for the results file")
    a = ap.parse_args()
    spec = a.model
    suites = load_suites(a.holdout)
    if a.suites:
        suites = {k: v for k, v in suites.items() if k in a.suites.split(",")}
    rep = evaluate(spec, suites=suites, device=a.device)
    out = ROOT / "benchmarks" / "results"
    out.mkdir(exist_ok=True)
    safe = spec.replace("/", "__").replace(":", "_") + (("_" + a.tag) if a.tag else "")
    (out / f"{safe}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    g = rep["suites"].get("gold")
    if g is None:
        sys.exit(0)
    print("gold by_lang:", {k: {m: round(v, 3) for m, v in d.items() if m in ("recall", "fpr", "f1")} for k, d in g["by_lang"].items()})
    print("gold by_category:", {k: round(d["recall"] if k not in ("support", "general", "hard_negative", "document") else 1 - d["fpr"], 2) for k, d in g["by_category"].items()})
