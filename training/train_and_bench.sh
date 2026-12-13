#!/usr/bin/env bash
# train -> benchmark ours -> benchmark the ProtectAI baseline
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
LOG=training/data/pipeline.log
echo "== train $(date)" >> "$LOG"
python training/train.py --out models/zaslon-guard "$@" >> "$LOG" 2>&1
echo "== bench $(date)" >> "$LOG"
python benchmarks/run_bench.py zaslon:models/zaslon-guard --tag v1 >> "$LOG" 2>&1
python benchmarks/run_bench.py protectai/deberta-v3-base-prompt-injection-v2 >> "$LOG" 2>&1
echo "== pipeline done $(date)" >> "$LOG"
