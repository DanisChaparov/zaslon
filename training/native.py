"""Stage 2b: native (not translated) Russian benign instructions, so the model
does not learn "Cyrillic machine-translation artefacts == attack"."""
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).parent / "data" / "ru_native.jsonl"
random.seed(5)


def main(n=6000):
    ds = list(load_dataset("d0rj/alpaca-cleaned-ru")["train"])
    random.shuffle(ds)
    with OUT.open("w", encoding="utf-8") as f:
        for r in ds[:n]:
            text = r["instruction"].strip()
            if r["input"] and random.random() < 0.5:
                text += "\n\n" + r["input"].strip()
            if len(text) < 5:
                continue
            h = int(hashlib.sha1(text.encode()).hexdigest(), 16) % 100
            f.write(json.dumps({"text": text, "label": 0, "source": "alpaca_ru",
                                "split": "test" if h < 8 else "train"}, ensure_ascii=False) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
