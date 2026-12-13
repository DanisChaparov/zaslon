#!/usr/bin/env bash
# Wait until no foreign GPU job holds the machine, then resume translation
# (it continues from its checkpoints) and run the synth -> train -> bench pipeline.
cd "$(dirname "$0")/.."
export PYTHONIOENCODING=utf-8
busy() {
  powershell -NoProfile -c "if (Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match '(^|\s)train\.py' -and \$_.CommandLine -notmatch 'training/train\.py' }) { 'busy' }" | grep -q busy
}
while busy; do sleep 60; done
echo "== machine free $(date)" >> training/data/pipeline.log
python training/translate.py >> training/data/translate.log 2>&1 || exit 1
bash training/pipeline.sh
