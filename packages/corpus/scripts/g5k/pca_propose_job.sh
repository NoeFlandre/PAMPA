#!/usr/bin/env bash
# CPU job, after the axis names are reviewed: the corpus card with the two PCA maps, and a pull request.
# Usage: pca_propose_job.sh <release>  (a tag or a commit of the corpus, the one the maps were computed from)
set -euo pipefail
RELEASE="${1:?give the corpus release, a tag or a commit}"
source "$(dirname "$0")/env.sh"
OUT="$WORK/release"
pampa-corpus pca-propose --revision "$RELEASE" --out "$OUT/out" --work "$OUT/work"
