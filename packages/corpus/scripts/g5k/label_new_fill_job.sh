#!/usr/bin/env bash
# CPU job, once every work shard is labelled: commit the labels of the new sentences to pull request PR.
# Usage: PR=<pull request> label_new_fill_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus label-new-fill --pr "${PR:?}" --work "$WORK/scratch"
