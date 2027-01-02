#!/usr/bin/env bash
# GPU job (submitted by the launcher, pampa_common.dispatch): embed work shards for about 50 minutes.
# EMBED_BUCKET names another bucket than the one of the releases, for a check (gpu_check_job.sh).
set -euo pipefail
source "$(dirname "$0")/env.sh"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus embed-work \
  --work "$WORK/scratch" --offset "${OAR_JOB_ID:-0}" --budget-minutes "${MINUTES:-50}"
