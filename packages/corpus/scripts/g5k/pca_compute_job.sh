#!/usr/bin/env bash
# CPU job: PCA of the multilingual and English (original and translated) relevant sentences of a release's
# pull request, at its places; the outputs go to the bucket for card_render_job.sh.
# Usage: PR=<pull request> pca_compute_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
pampa-corpus pca-compute --pr "${PR:?}" --work "$WORK/work"
