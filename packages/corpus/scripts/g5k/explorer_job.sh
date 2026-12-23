#!/usr/bin/env bash
# CPU job: build the explorer Space's data from a corpus release (cells, sample, FAISS index, manifest), then
# open a pull request with it on the dataset and one with the app of space/ on the Space (merge the data first).
# Everything stays in node-local /tmp (~100 GB for the release), nothing in $HOME.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "scripts/g5k/explorer_job.sh v2.3"
# The release is a tag or a commit.
set -euo pipefail
source "$(dirname "$0")/env.sh"
RELEASE="${1:-v2.3}"
df -h /tmp | tail -1
pampa-corpus explorer-build --release "$RELEASE" \
    --scratch "$WORK/release" --out "$WORK/out"
ls -la "$WORK/out"
pampa-corpus explorer-publish --data "$WORK/out" --app "$SRC/space"
