#!/usr/bin/env bash
# GPU job: label the planned texts with the benchmark's model (SGLang + DSpark) on this node's GPU, from
# the label image (CUDA toolkit and SGLang built in).
# Usage: LABEL_BUCKET=<owner>/<bucket> label_job.sh
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus label-work \
  --bucket "${LABEL_BUCKET:?set LABEL_BUCKET}" --work "$WORK/scratch"
