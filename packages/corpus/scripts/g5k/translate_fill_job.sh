#!/usr/bin/env bash
# CPU job, once every work shard is translated: fill the untranslated rows of a pull request of the dataset
# and commit the data files it rewrote to it.
# Usage: PR=<pull request> translate_fill_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus translate-fill --pr "${PR:?}" --out "$WORK/out" --work "$WORK/scratch"
