#!/usr/bin/env bash
# Zaslon Lite: distil the guard model into multilingual-e5-small for fast CPU inference
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
LOG=training/data/pipeline.log
echo "== train lite $(date)" >> "$LOG"
python training/train.py --base intfloat/multilingual-e5-small --teacher models/zaslon-guard \
  --out "${LITE_OUT:-models/zaslon-lite}" --lr 5e-5 --bs 32 --epochs 3 >> "$LOG" 2>&1 || { echo "== lite train failed" >> "$LOG"; exit 1; }
echo "== bench lite $(date)" >> "$LOG"
python benchmarks/run_bench.py zaslon:${LITE_OUT:-models/zaslon-lite} --tag lite >> "$LOG" 2>&1
python benchmarks/run_bench.py zaslon:${LITE_OUT:-models/zaslon-lite} --holdout --suites holdout,holdout2 --tag lite_holdout >> "$LOG" 2>&1
CUDA_VISIBLE_DEVICES="" python benchmarks/latency.py "${LITE_OUT:-models/zaslon-lite}" >> "$LOG" 2>&1
echo "== lite done $(date)" >> "$LOG"
