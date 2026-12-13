#!/usr/bin/env bash
# synth -> train -> benchmark, once translation has produced both language files
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
LOG=training/data/pipeline.log
until [ -f training/data/kk_mt.jsonl ] && grep -q "^kk done" training/data/translate.log; do sleep 20; done
echo "== synth $(date)" >> "$LOG"
python training/synth.py "${SYNTH_BATCHES:-30}" >> "$LOG" 2>&1
echo "== train $(date)" >> "$LOG"
python training/train.py --out models/zaslon-guard >> "$LOG" 2>&1
echo "== bench $(date)" >> "$LOG"
python benchmarks/run_bench.py zaslon:models/zaslon-guard --tag v1 >> "$LOG" 2>&1
python benchmarks/run_bench.py protectai/deberta-v3-base-prompt-injection-v2 >> "$LOG" 2>&1
echo "== pipeline done $(date)" >> "$LOG"
