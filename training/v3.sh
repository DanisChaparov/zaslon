#!/usr/bin/env bash
# v3: retrain with agent / technical-question data, then score the frozen Holdout-2 once
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
LOG=training/data/pipeline.log
echo "== train v3 $(date)" >> "$LOG"
python training/train.py --out models/zaslon-guard-v3 --epochs 2.5 --bs 16 --accum 2 >> "$LOG" 2>&1 \
  || { echo "== v3 train failed" >> "$LOG"; exit 1; }
echo "== bench v3 $(date)" >> "$LOG"
python benchmarks/run_bench.py zaslon:models/zaslon-guard-v3 --tag v3 >> "$LOG" 2>&1
for m in zaslon:models/zaslon-guard-v3 zaslon:models/zaslon-guard-v2 protectai/deberta-v3-base-prompt-injection-v2; do
  python benchmarks/run_bench.py "$m" --holdout --suites holdout2 --tag holdout2 >> "$LOG" 2>&1
done
echo "== v3 done $(date)" >> "$LOG"
