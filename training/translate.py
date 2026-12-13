"""Stage 2: machine-translate a stratified sample of the English corpus into
Russian and Kazakh with NLLB-200. Each translated row keeps the split of its
English source, so test translations never touch training.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

DATA = Path(__file__).parent / "data"
MODEL = "facebook/nllb-200-distilled-600M"
# (target, nllb code, train per label, test per label)
TARGETS = [("ru", "rus_Cyrl", 2600, 450), ("kk", "kaz_Cyrl", 1300, 250)]
MAX_CHARS = 1500     # long jailbreaks: translate the head only
SEG_CHARS = 350      # NLLB degrades on long inputs; translate in segments
BATCH = 32
BLOCK = 300          # rows translated between checkpoints




def segments(text: str) -> list[str]:
    out = []
    for line in text[:MAX_CHARS].split("\n"):
        line = line.strip()
        if not line:
            out.append("")
            continue
        parts = re.split(r"(?<=[.!?])\s+", line)
        buf = ""
        for p in parts:
            if buf and len(buf) + len(p) > SEG_CHARS:
                out.append(buf)
                buf = p
            else:
                buf = (buf + " " + p).strip()
        if buf:
            out.append(buf[: SEG_CHARS * 2])
    return out


def stratified(rows, split, per_label):
    picked = []
    for label in (0, 1):
        pool = [r for r in rows if r["split"] == split and r["label"] == label]
        by_src = defaultdict(list)
        for r in pool:
            by_src[r["source"]].append(r)
        # round-robin over sources so small corpora are not drowned out
        for v in by_src.values():
            random.shuffle(v)
        srcs = list(by_src.values())
        while len([p for p in picked if p["label"] == label]) < per_label and any(srcs):
            for v in srcs:
                if v:
                    picked.append(v.pop())
    return picked


@torch.inference_mode()
def translate_all(texts, tok, model, tgt_code):
    segs, owner = [], []
    for i, t in enumerate(texts):
        for s in segments(t):
            segs.append(s)
            owner.append(i)
    order = sorted(range(len(segs)), key=lambda k: len(segs[k]))
    result = [""] * len(segs)
    bos = tok.convert_tokens_to_ids(tgt_code)
    todo = [k for k in order if segs[k]]
    for b in range(0, len(todo), BATCH):
        idx = todo[b:b + BATCH]
        enc = tok([segs[k] for k in idx], return_tensors="pt", padding=True,
                  truncation=True, max_length=256).to("cuda")
        gen = model.generate(**enc, forced_bos_token_id=bos, max_new_tokens=320,
                             num_beams=2)
        for k, txt in zip(idx, tok.batch_decode(gen, skip_special_tokens=True)):
            result[k] = txt
        if (b // BATCH) % 20 == 0:
            print(f"  {tgt_code} {b}/{len(todo)}", flush=True)
    joined = defaultdict(list)
    for k, i in enumerate(owner):
        joined[i].append(result[k])
    return ["\n".join(joined[i]).strip() for i in range(len(texts))]


def main():
    rows = [json.loads(l) for l in (DATA / "en.jsonl").open(encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    only = sys.argv[1:]  # optional: restrict to some targets
    for lang, code, n_train, n_test in TARGETS:
        if only and lang not in only:
            continue
        random.seed(f"zaslon-{lang}")  # same sample on every run, so a resume lines up
        sample = stratified(rows, "train", n_train) + stratified(rows, "test", n_test)
        # Translated rows are appended block by block to a .part file, so a run
        # killed halfway (OOM, reboot) resumes where it stopped.
        part = DATA / f"{lang}_mt.part.jsonl"
        done = {}
        if part.exists():
            for line in part.open(encoding="utf-8"):
                r = json.loads(line)
                done[r["i"]] = r["text"]
        todo = [i for i in range(len(sample)) if i not in done]
        print(lang, "translating", len(todo), "of", len(sample), "rows", flush=True)
        with part.open("a", encoding="utf-8") as f:
            for b in range(0, len(todo), BLOCK):
                idx = todo[b:b + BLOCK]
                out = translate_all([sample[i]["text"] for i in idx], tok, model, code)
                for i, t in zip(idx, out):
                    f.write(json.dumps({"i": i, "text": t}, ensure_ascii=False) + "\n")
                    done[i] = t
                f.flush()
                print(f"{lang} rows {len(done)}/{len(sample)}", flush=True)
        with (DATA / f"{lang}_mt.jsonl").open("w", encoding="utf-8") as f:
            for i, r in enumerate(sample):
                t = done[i]
                if len(t) < 3:
                    continue
                f.write(json.dumps({"text": t, "label": r["label"], "source": r["source"] + f"_mt_{lang}",
                                    "split": r["split"]}, ensure_ascii=False) + "\n")
        print(lang, "done", flush=True)


if __name__ == "__main__":
    main()
