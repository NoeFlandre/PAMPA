#!/usr/bin/env bash
# OAR CPU job: the location-only nearest neighbours of one root (`knn-geo`), in node-local storage,
# sent to a Hub pull request by the command itself (--pr refs/pr/N adds to an open one): nothing comes back to the home but the logs. For example:
#   GR_ROOT=gr-eval oarsub -q abaca -p "gpu_count=0 AND memnode>=65536" -l nodes=1,walltime=1:00 \
#     -n gr-knn-geo -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err \
#     "bash gr-eval/code/scripts/g5k/knn_geo.sh --pool eunis/sentences/yes/lfm25"
# The sample is staged (see stage.sh).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
source "$(dirname "${BASH_SOURCE[0]}")/stage.sh"
W="/tmp/gr-knn-geo-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
stage_root "$W/root"
pampa-assessment knn-geo "$@" --root "$W/root"
