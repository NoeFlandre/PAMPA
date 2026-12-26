#!/usr/bin/env bash
# OAR GPU job: experiments 2 and 3 (nearest neighbours) of one root, in node-local
# storage, for pools and vectors too big for the 25 GB home. For example:
#   GR_ROOT=<root> oarsub -q abaca \
#     -p "cluster='granite'" -l gpu=1,walltime=8:00 -n gr-knn \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash <root>/code/scripts/g5k/knn.sh"
# The sample is staged (see stage.sh). The vectors come from one copy of the corpus folder,
# the missing ones are embedded here, and only knn/ and knn_places/ go back home.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
W="/tmp/gr-knn-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
start_image
export HF_HOME="$W/hf" HF_XET_HIGH_PERFORMANCE=1
source "$(dirname "${BASH_SOURCE[0]}")/stage.sh"
R="$W/root"
stage_root "$R"
# The embedding model at the revision that embedded the corpus (embedding.MODEL_REVISION), on node-local storage.
embedder="$(in_image python -c 'from pampa_assessment import embedding as e; print(e.MODEL_ID, e.MODEL_REVISION)')"
read -r embed_id embed_rev <<< "$embedder"
in_image hf download "$embed_id" --revision "$embed_rev" --local-dir "$W/harrier" > /dev/null
run() { pampa-assessment "$@" --root "$R"; }
run knn-vectors
rm -rf "$HF_HOME"
run knn-embed --model-dir "$W/harrier"
run knn
run knn-places
cp -R "$R/knn" "$R/knn_places" "$R/embedded.json" "$ROOT/"
