#!/usr/bin/env bash
# CPU job, once every work shard is split: commit the new sentences to pull request PR.
# FOLDER is what gained_scan_job.sh wrote (default ~/gained).
# Usage: PR=<pull request> split_new_fill_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus split-new-fill --pr "${PR:?}" --folder "${FOLDER:-$HOME/gained}" --work "$WORK/scratch"
