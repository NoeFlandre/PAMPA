#!/usr/bin/env bash
# GPU job (submitted by the launcher, pampa_common.dispatch): label work shards for about 50 minutes, from the
# label image (CUDA toolkit and SGLang built in).
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus label-new-work \
  --work "$WORK/scratch" --offset "${OAR_JOB_ID:-0}" --budget-minutes "${MINUTES:-50}"
