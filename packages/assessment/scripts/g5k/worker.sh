#!/usr/bin/env bash
# OAR GPU worker, submitted by the launcher (one GPU): worker.sh WALLTIME_MINUTES
# Copies the model to the node and runs from the image, then answers items of this
# site's queue until the queue stays empty or the walltime nears its end.
set -euo pipefail
WALLTIME_MIN="${1:?usage: worker.sh WALLTIME_MINUTES}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

SCRATCH=/tmp
if [ "$(df --output=avail -k /tmp | tail -n 1)" -lt 25000000 ]; then SCRATCH=/dev/shm; fi
W="$SCRATCH/gr-$OAR_JOB_ID"
mkdir -p "$W/model"
trap 'rm -rf "$W"' EXIT

start_image
rsync -a --exclude READY "$ROOT/model/" "$W/model/"

GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
MEM="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -n 1)"
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# The guard notes the items the worker crashed on, so that the launcher can give them up.
in_image python -m pampa_common.dispatch.guard "$ROOT" "$OAR_JOB_ID" \
  pampa-assessment work --root "$ROOT" --job "$OAR_JOB_ID" --model-dir "$W/model" \
  --walltime-minutes "$((WALLTIME_MIN - SECONDS / 60))" --gpu-memory-mib "$MEM" --gpu "$GPU"
