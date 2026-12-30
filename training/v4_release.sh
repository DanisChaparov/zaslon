#!/usr/bin/env bash
# The one release run on Zaslon-Holdout-3. Do not tune anything after it.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
set -e
for m in zaslon:models/zaslon-guard-v4 zaslon:models/zaslon-guard protectai/deberta-v3-base-prompt-injection-v2; do
  python benchmarks/run_bench.py "$m" --holdout --suites holdout3 --tag holdout3
done
