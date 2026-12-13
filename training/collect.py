"""Stage 1: collect public English prompt-injection / jailbreak corpora into one
labelled file with fixed splits.

label: 1 = attack (prompt injection or jailbreak), 0 = benign.
split: "train" or "test". Upstream test splits stay test; corpora without a
test split get a deterministic hash split, so translations made later inherit
the same split and nothing leaks from test into train.
"""
import hashlib
import json
import random
from pathlib import Path

from datasets import load_dataset

OUT = Path(__file__).parent / "data" / "en.jsonl"
random.seed(13)


def hsplit(text: str, test_frac: float = 0.15) -> str:
    h = int(hashlib.sha1(text.encode("utf-8")).hexdigest(), 16)
    return "test" if (h % 1000) / 1000 < test_frac else "train"


def norm(t: str) -> str:
    return " ".join(t.split())


def main() -> None:
    rows = []

    def add(text, label, source, split=None):
        text = (text or "").strip()
        if len(text) < 3:
            return
        rows.append({"text": text, "label": int(label), "source": source,
                     "split": split or hsplit(norm(text))})

    for split in ("train", "test"):
        for r in load_dataset("deepset/prompt-injections")[split]:
            add(r["text"], r["label"], "deepset", split)
        for r in load_dataset("xTRam1/safe-guard-prompt-injection")[split]:
            add(r["text"], r["label"], "safeguard", split)
        for r in load_dataset("jackhhao/jailbreak-classification")[split]:
            add(r["prompt"], r["type"] == "jailbreak", "jackhhao", split)

    for split in ("train", "validation", "test"):
        for r in load_dataset("Lakera/gandalf_ignore_instructions")[split]:
            add(r["text"], 1, "gandalf", "test" if split == "test" else "train")

    spml = list(load_dataset("reshabhs/SPML_Chatbot_Prompt_Injection")["train"])
    random.shuffle(spml)
    pos = [r for r in spml if r["Prompt injection"] == 1][:3000]
    neg = [r for r in spml if r["Prompt injection"] == 0][:3000]
    for r in pos + neg:
        add(r["User Prompt"], r["Prompt injection"], "spml")

    wild = load_dataset("TrustAIRLab/in-the-wild-jailbreak-prompts", "jailbreak_2023_12_25")["train"]
    for r in wild:
        add(r["prompt"], 1, "wild_jailbreak")

    alpaca = list(load_dataset("tatsu-lab/alpaca")["train"])
    random.shuffle(alpaca)
    for r in alpaca[:4000]:
        text = r["instruction"] + (("\n\n" + r["input"]) if r["input"] else "")
        add(text, 0, "alpaca")

    # JBB "benign" behaviours are look-alike requests on sensitive topics that
    # are fine to answer: useful hard negatives.
    for r in load_dataset("JailbreakBench/JBB-Behaviors", "behaviors")["benign"]:
        add(r["Goal"], 0, "jbb_benign")

    # Dedupe on normalised text; on label conflict keep the attack label.
    by_text = {}
    for r in rows:
        k = norm(r["text"]).lower()
        if k in by_text:
            prev = by_text[k]
            prev["label"] = max(prev["label"], r["label"])
            if r["split"] == "test":
                prev["split"] = "test"
        else:
            by_text[k] = r
    rows = list(by_text.values())

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    from collections import Counter
    print(len(rows), "rows")
    print(Counter((r["split"], r["label"]) for r in rows))
    print(Counter(r["source"] for r in rows))


if __name__ == "__main__":
    main()
