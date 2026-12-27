#!/usr/bin/env bash
# CPU job: one step of the check of the translation and embedding jobs against the published Corpus.
#   plan --release v5.3 [--broken]   queue published sentences in the buckets of both jobs
#   report                           compare what the GPU jobs made with what is published (status 1 on a failure)
#   clear                            delete the check's files from the buckets
# Between plan and report, run translate_job.sh and embed_job.sh, by hand or through the dispatcher. The
# translation needs the converted model in its bucket (convert_model.sh). Nothing is written to the dataset.
# Usage: gpu_check_job.sh <plan|report|clear> [OPTIONS]
set -euo pipefail
STEP="${1:?usage: gpu_check_job.sh plan|report|clear [OPTIONS]}"
source "$(dirname "$0")/env.sh"
if [ "$STEP" = clear ]; then
  pampa-corpus gpu-check-clear
else
  pampa-corpus "gpu-check-$STEP" --scratch "$WORK/scratch" "${@:2}"
fi
