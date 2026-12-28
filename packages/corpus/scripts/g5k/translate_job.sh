#!/usr/bin/env bash
# GPU job (submitted by the launcher, pampa_common.dispatch): translate work shards for about 50 minutes.
set -euo pipefail
source "$(dirname "$0")/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus translate-work \
  --work "$WORK/scratch" --offset "${OAR_JOB_ID:-0}" --budget-minutes "${MINUTES:-50}"
