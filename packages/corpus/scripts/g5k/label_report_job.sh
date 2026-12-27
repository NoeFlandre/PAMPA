#!/usr/bin/env bash
# CPU job: compare the labelling check's decisions with the dataset's labels; with LABEL_REMOVE=1, delete its bucket.
# With LABEL_AT_LEAST=0.98, it fails when fewer of the labels are the same, and keeps the bucket.
# Usage: LABEL_BUCKET=<owner>/<bucket> [LABEL_REMOVE=1] [LABEL_AT_LEAST=<share>] label_report_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus label-report \
  --bucket "${LABEL_BUCKET:?set LABEL_BUCKET}" --scratch "$WORK/scratch" ${LABEL_AT_LEAST:+--at-least "$LABEL_AT_LEAST"}
if [[ "${LABEL_REMOVE:-0}" == 1 ]]; then
  pampa-corpus label-remove --bucket "$LABEL_BUCKET"
fi
