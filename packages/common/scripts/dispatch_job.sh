#!/usr/bin/env bash
# One-hour CPU job that runs the GPU dispatcher (pampa_common.dispatch), then resubmits itself until the
# project reports nothing pending. CONFIG is a dispatcher TOML file, e.g. packages/corpus/configs/translate.toml:
#   oarsub -q abaca -p 'gpu_count=0' -l nodes=1,walltime=1:00 \
#     "bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh ~/pampa-src/configs/translate.toml"
# Everything it installs lives in node-local /tmp and is deleted when it ends. The project's ``pending``
# command may keep its own files in $DISPATCH_SCRATCH. Logs: ~/pampa-logs/dispatch/<config>.log.
set -uo pipefail
CONFIG="${1:?config file}"
COMMON="$(cd "$(dirname "$0")/.." && pwd)"
LOGS="$HOME/pampa-logs/dispatch"
LOG="$LOGS/$(basename "$CONFIG" .toml).log"
export DISPATCH_SCRATCH="/tmp/pampa-dispatch-${OAR_JOB_ID:-$$}"
trap 'rm -rf "$DISPATCH_SCRATCH"' EXIT
mkdir -p "$LOGS" "$DISPATCH_SCRATCH"
export UV_CACHE_DIR="$DISPATCH_SCRATCH/uv-cache" UV_PROJECT_ENVIRONMENT="$DISPATCH_SCRATCH/venv"
python3 -m venv "$DISPATCH_SCRATCH/uv" && "$DISPATCH_SCRATCH/uv/bin/pip" install --quiet uv
echo "node: $(hostname)  start: $(date)" >> "$LOG"
timeout 3000 "$DISPATCH_SCRATCH/uv/bin/uv" run --project "$COMMON" --frozen --no-dev \
  python -m pampa_common.dispatch run "$CONFIG" >> "$LOG" 2>&1
status=$?
echo "dispatcher stopped ($status): $(date)" >> "$LOG"
if [ "$status" -eq 0 ]; then
  echo "nothing pending; not resubmitting" >> "$LOG"
  exit 0
fi
# oarsub exists only on the frontends: submit through the site's frontend.
SITE="$(hostname -f | cut -d. -f2)"
for _ in $(seq 1 15); do
  out=$(ssh -o BatchMode=yes -o ConnectTimeout=20 "$SITE" "oarsub -q abaca -n dispatch -p 'gpu_count=0' -l nodes=1,walltime=1:00 -O '$LOGS/%jobid%.out' -E '$LOGS/%jobid%.err' 'bash $COMMON/scripts/dispatch_job.sh $CONFIG'" 2>&1)
  if grep -q OAR_JOB_ID <<<"$out"; then
    echo "resubmitted: $(echo "$out" | grep OAR_JOB_ID)" >> "$LOG"
    exit 0
  fi
  sleep 30
done
echo "resubmit gave up" >> "$LOG"
