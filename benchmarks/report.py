"""Render benchmark result files as a Markdown table.

    python benchmarks/report.py results/zaslon_models__zaslon-guard_v2.json results/protectai__....json
"""
import json
import sys
from pathlib import Path

SUITES = [("gold", "Zaslon-Gold (ru/kk, ручной)"), ("holdout", "Zaslon-Holdout (заморожен)"),
          ("ru_mt", "Русский (перевод test)"), ("kk_mt", "Казахский (перевод test)"),
          ("en", "Английский (test)"), ("ru_native", "Обычные русские запросы")]


def name(rep):
    m = rep["model"]
    return "**Zaslon**" if m.startswith("zaslon:") else m.split("/")[-1]


def cell(m, key):
    if key == "ru_native":
        return f"FPR {m['fpr'] * 100:.1f}%"
    auc = f" · AUC {m['auc']:.3f}" if "auc" in m else ""
    return f"F1 {m['f1']:.3f} · R {m['recall']:.2f} · FPR {m['fpr'] * 100:.1f}%{auc}"


def main(paths):
    # "a.json+b.json" merges the suites of several result files of one model
    reps = []
    for arg in paths:
        merged = None
        for p in arg.split("+"):
            r = json.loads(Path(p).read_text(encoding="utf-8"))
            if merged is None:
                merged = r
            else:
                merged["suites"].update(r["suites"])
        reps.append(merged)
    cols = [s for s in SUITES if any(s[0] in r["suites"] for r in reps)]
    print("| Модель | " + " | ".join(c[1] for c in cols) + " |")
    print("|---|" + "---|" * len(cols))
    for r in reps:
        print(f"| {name(r)} | " + " | ".join(cell(r["suites"][k], k) if k in r["suites"] else "—"
                                             for k, _ in cols) + " |")


if __name__ == "__main__":
    main(sys.argv[1:])
