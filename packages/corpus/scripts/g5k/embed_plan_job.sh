#!/usr/bin/env bash
# CPU job, once the pull request's rows are translated: queue the relevant texts with no vector in the bucket
# and record the vectors no text needs. The node needs about 120 GB free in /tmp (the two vector folders).
# FOLDER=embeddings plans that folder alone, which needs no translation (likewise embed_fill_job.sh).
# Usage: PR=<pull request> [FOLDER=embeddings|embeddings_en] embed_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
pampa-corpus embed-plan --pr "${PR:?}" --work "$WORK/scratch" ${FOLDER:+--vectors "$FOLDER"}
