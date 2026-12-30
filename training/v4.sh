#!/usr/bin/env bash
# v0.3: retrain with role-play / exfiltration data, then score the frozen Holdout-3 once.
# Needs the data files from collect.py, translate.py, native.py and compose.py in training/data.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
for f in en ru_mt kk_mt ru_native ru_compose ru_compose2; do
  [ -f "training/data/$f.jsonl" ] || { echo "missing training/data/$f.jsonl: v0.3 would not be comparable with v0.2"; exit 1; }
done
[ -f models/zaslon-guard/config.json ] || { echo "missing models/zaslon-guard: run zaslon download"; exit 1; }
set -eo pipefail
python training/compose3.py
python training/train.py --out models/zaslon-guard-v4 --epochs 2.5 --bs 16 --accum 2 2>&1 | tee training/data/v4_train.log
# dev check: Gold and the public test splits, new model next to the released one
for m in models/zaslon-guard-v4 models/zaslon-guard; do
  python benchmarks/run_bench.py "zaslon:$m" --tag v0.3dev
done
echo
echo "Look at the dev numbers above. If false alarms grew, fix the data first."
echo "When happy, run the frozen test ONCE:  bash training/v4_release.sh"
