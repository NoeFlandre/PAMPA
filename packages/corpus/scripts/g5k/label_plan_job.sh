#!/usr/bin/env bash
# CPU job: sample corpus rows and upload their tokenized prompts to the labelling check's bucket.
# Usage: LABEL_BUCKET=<owner>/<bucket> [LABEL_SAMPLE=48] label_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus label-plan \
  --bucket "${LABEL_BUCKET:?set LABEL_BUCKET}" --work "$WORK/scratch" --sample "${LABEL_SAMPLE:-48}"
