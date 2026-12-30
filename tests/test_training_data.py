import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "training"))
import compose3  # noqa: E402


def test_compose3_is_balanced_unique_and_far_from_benchmarks():
    rows, _ = compose3.build()
    texts = [r["text"] for r in rows]
    assert len(set(texts)) == len(texts)
    labels = Counter(r["label"] for r in rows)
    assert abs(labels[0] - labels[1]) < 0.2 * len(rows)
    assert not any(ch in t for t in texts for ch in ("{", "  ") if "{всё" not in t)
    bench = compose3.benchmark_grams()
    assert not any(compose3.resembles(t, bench) for t in texts[::7])


def test_holdout3_file_matches_its_source():
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import build_holdout3 as h
    rows = [json.loads(x) for x in (ROOT / "benchmarks/zaslon_holdout3.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["text"] for r in rows] == [r[2] for r in h.ROWS]
    assert len({r["text"] for r in rows}) == len(rows)
