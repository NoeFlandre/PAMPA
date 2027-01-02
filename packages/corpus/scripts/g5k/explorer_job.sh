#!/usr/bin/env bash
# CPU job: build the explorer Space's data from a corpus release (cells, sample, FAISS index, manifest), then
# open a pull request with it on the dataset and one with the app of space/ on the Space.
# The Space shows the data once DATA_REVISION in space/app.py names its merged commit.
# Everything stays in node-local /tmp (~100 GB for the release), nothing in $HOME.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=6:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "scripts/g5k/explorer_job.sh <release>"
# The release is a tag or a commit. It has no default, so a job never builds from an old one unasked.
set -euo pipefail
RELEASE="${1:?give the corpus release, a tag or a commit}"
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
pampa-corpus explorer-build --revision "$RELEASE" \
    --work "$WORK/release" --out "$WORK/out"
ls -la "$WORK/out"
pampa-corpus explorer-publish --folder "$WORK/out" --app "$SRC/space"
