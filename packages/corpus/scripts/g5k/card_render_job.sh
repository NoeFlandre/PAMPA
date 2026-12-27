#!/usr/bin/env bash
# CPU job, once a release's pull request holds every file: render its card (statistics, figures, the two PCA
# maps from the bucket of pca_compute_job.sh, STAC) and commit it to the pull request. It downloads the
# data, polygons and decisions (about 20 GB in /tmp), and counts the vectors without downloading them.
# Usage: PR=<pull request> card_render_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus card-render --pr "${PR:?}" --out "$WORK/out" --work "$WORK/work"
