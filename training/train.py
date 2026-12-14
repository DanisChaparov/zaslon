"""Fine-tune the Zaslon guard classifier.

    python training/train.py --base microsoft/mdeberta-v3-base --out models/zaslon-guard

Training data = every *.jsonl in training/data with split == "train"
(English corpora, NLLB translations, native Russian instructions, synthetic
Russian/Kazakh attacks and hard negatives). A 5% slice of train is held out
for early stopping; the real evaluation is benchmarks/run_bench.py.
"""
import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

DATA = Path(__file__).parent / "data"


def load_rows():
    rows = []
    for p in sorted(DATA.glob("*.jsonl")):
        if p.name.endswith(".part.jsonl"):  # translation checkpoints, unlabelled
            continue
        for line in p.open(encoding="utf-8"):
            r = json.loads(line)
            if r.get("split", "train") == "train":
                rows.append(r)
    return rows


@torch.inference_mode()
def attach_teacher_probs(path, rows, max_len, batch=64):
    """Store the teacher's logits on every training row (row["teacher"])."""
    tok = AutoTokenizer.from_pretrained(path)
    teacher = AutoModelForSequenceClassification.from_pretrained(path, dtype=torch.float32).cuda().eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["text"]))
    for k in range(0, len(order), batch):
        idx = order[k:k + batch]
        enc = tok([rows[i]["text"] for i in idx], truncation=True, max_length=max_len, padding=True,
                  return_tensors="pt").to("cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = teacher(**enc).logits.float().cpu().tolist()
        for i, lg in zip(idx, logits):
            rows[i]["teacher"] = lg
    del teacher
    torch.cuda.empty_cache()
    print(f"teacher logits attached to {len(rows)} rows", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="microsoft/mdeberta-v3-base")
    ap.add_argument("--out", default="models/zaslon-guard")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1,
                    help="split each batch into this many micro-batches (same effective batch, less VRAM)")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--source_cap", type=float, default=0.12,
                    help="max share of sampling mass any single source may take")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--teacher", help="path of a trained guard model to distil from")
    ap.add_argument("--alpha", type=float, default=0.7, help="weight of the distillation term")
    ap.add_argument("--temp", type=float, default=2.0, help="distillation temperature")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    rows = load_rows()
    random.shuffle(rows)
    n_val = max(500, len(rows) // 20)
    val, train = rows[:n_val], rows[n_val:]
    print(f"train {len(train)}  val {len(val)}")
    print("labels", Counter(r["label"] for r in train))
    src = Counter(r["source"] for r in train)
    print("sources", src.most_common())

    # Per-row weight: each source gets mass proportional to its size but capped,
    # then classes are balanced to 50/50.
    total = len(train)
    src_mass = {s: min(n / total, args.source_cap) for s, n in src.items()}
    w = np.array([src_mass[r["source"]] / src[r["source"]] for r in train])
    y = np.array([r["label"] for r in train])
    for lab in (0, 1):
        w[y == lab] *= 0.5 / w[y == lab].sum()

    if args.teacher:
        attach_teacher_probs(args.teacher, train, args.max_len)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base, num_labels=2, id2label={0: "benign", 1: "attack"}, label2id={"benign": 0, "attack": 1},
        dtype=torch.float32)  # the checkpoint is stored in fp16; AdamW on fp16 params gives NaN
    model.cuda()

    def collate(batch):
        enc = tok([b["text"] for b in batch], truncation=True, max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor([b["label"] for b in batch])
        if "teacher" in batch[0]:  # training rows only; validation has no teacher logits
            enc["teacher"] = torch.tensor([b["teacher"] for b in batch])
        return enc

    def step_loss(b):
        teacher = b.pop("teacher", None)
        out = model(**b)
        if teacher is None:
            return out.loss
        # distillation: hard-label CE plus KL to the teacher's softened distribution
        t = args.temp
        soft = torch.nn.functional.kl_div(
            torch.log_softmax(out.logits.float() / t, -1),
            torch.log_softmax(teacher.float() / t, -1), log_target=True, reduction="batchmean") * t * t
        return (1 - args.alpha) * out.loss + args.alpha * soft

    steps_per_epoch = math.ceil(len(train) / args.bs)
    total_steps = int(steps_per_epoch * args.epochs)
    sampler = WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=total_steps * args.bs,
                                    replacement=True)
    micro = args.bs // args.accum
    dl = DataLoader(train, batch_size=micro, sampler=sampler, collate_fn=collate, num_workers=0)
    vdl = DataLoader(val, batch_size=32, collate_fn=collate)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * total_steps), total_steps)

    def evaluate():
        model.eval()
        ps, ys = [], []
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in vdl:
                labels = b.pop("labels")
                logits = model(**{k: v.cuda() for k, v in b.items()}).logits.float()
                ps += logits.softmax(-1)[:, 1].tolist()
                ys += labels.tolist()
        model.train()
        ps, ys = np.array(ps), np.array(ys)
        return roc_auc_score(ys, ps), f1_score(ys, ps >= 0.5)

    out = Path(args.out)
    best = -1.0
    eval_every = max(200, total_steps // 12)
    model.train()
    t0 = time.time()
    batches = iter(dl)
    for step in range(1, total_steps + 1):
        for _ in range(args.accum):
            b = {k: v.cuda() for k, v in next(batches).items()}
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = step_loss(b)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at step {step}")
            (loss / args.accum).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        if step % 50 == 0:
            print(f"step {step}/{total_steps} loss {loss.item():.4f} {time.time() - t0:.0f}s", flush=True)
        if step % eval_every == 0 or step == total_steps:
            auc, f1 = evaluate()
            print(f"  eval step {step}: auc {auc:.4f} f1 {f1:.4f}", flush=True)
            if f1 > best:
                best = f1
                out.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(out)
                tok.save_pretrained(out)
                (out / "zaslon_train.json").write_text(json.dumps(
                    {**vars(args), "step": step, "val_auc": auc, "val_f1": f1, "n_train": len(train)}, indent=2))
                print(f"  saved -> {out}", flush=True)
    print("best val f1", best)


if __name__ == "__main__":
    main()
