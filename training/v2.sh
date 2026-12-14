#!/usr/bin/env bash
# v2: wait for the v1 benchmark run to finish, then retrain with the compositional data
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
LOG=training/data/pipeline.log
until grep -q "^== pipeline done" "$LOG"; do sleep 30; done
[ -d models/zaslon-guard-v1 ] || cp -r models/zaslon-guard models/zaslon-guard-v1
echo "== train v2 $(date)" >> "$LOG"
python training/train.py --out models/zaslon-guard-v2 --epochs 2.5 --bs 16 --accum 2 >> "$LOG" 2>&1 || { echo "== v2 train failed" >> "$LOG"; exit 1; }
echo "== bench v2 $(date)" >> "$LOG"
python benchmarks/run_bench.py zaslon:models/zaslon-guard-v2 --tag v2 >> "$LOG" 2>&1
echo "== v2 done $(date)" >> "$LOG"
