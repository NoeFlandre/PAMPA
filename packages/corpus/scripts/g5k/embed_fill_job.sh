#!/usr/bin/env bash
# CPU job, once every work shard is embedded: commit each vector folder of the pull request with its new
# vectors in and the vectors no text needs out (one commit per folder).
# Usage: PR=<pull request> [FOLDER=embeddings|embeddings_en] embed_fill_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus embed-fill --pr "${PR:?}" --work "$WORK/scratch" ${FOLDER:+--vectors "$FOLDER"}
