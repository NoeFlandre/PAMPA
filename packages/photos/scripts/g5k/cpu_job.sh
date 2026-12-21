#!/usr/bin/env bash
# Runs one pipeline command in a Grid'5000 CPU job: python -m pampa_photos COMMAND [OPTIONS], from the image CI
# built for this checkout's commit (image.sh), in the checkout (dataset/ and space/ are read from there). Downloads
# stay in the node's /tmp and are deleted at the end. Submit it from a frontend, for example in the Abaca queue,
# which has no daytime quota:
#   oarsub -q abaca -p gpu_count=0 -l host=1,walltime=1:00 -O pampa-logs/PAMPA-Photos/%jobid%.out \
#       -E pampa-logs/PAMPA-Photos/%jobid%.err "bash pampa/scripts/g5k/cpu_job.sh card"
# The repository it runs is the git checkout this script sits in (pampa/ or any other clone).
# Commands run this way: card, verify, landscape-score, landscape-mosaic preview|publish, mapillary-fetch,
# maps, origin, shape (python -m pampa_photos lists them all).
set -euo pipefail
[ $# -ge 1 ] || { echo "usage: cpu_job.sh COMMAND [OPTIONS]" >&2; exit 2; }
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BASE="/tmp/pampa-cpu-${OAR_JOB_ID:-$$}"
trap 'rm -rf "$BASE"' EXIT
mkdir -p "$BASE/work"
export HF_HOME="$BASE/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1 PHOTOS_WORK="$BASE/work"
IMAGE_REPO=cr.hf.co/noeflandre/pampa-photos IMAGE_PATHS=". ../common"  # the image of the last commit that touched this package or common
# shellcheck source=image.sh
source "$CODE/scripts/g5k/image.sh"
HF_TOKEN="$(hub_token)"
export HF_TOKEN
cd "$CODE"
in_image python -m pampa_photos "$@"
