#!/usr/bin/env bash
# CPU job: check that the tables of a version agree with each other, the vectors included (status 1 on a failure).
# It downloads the version to /tmp (about 100 GB with the vectors) and writes nothing to the Hub.
# Usage: crosscheck_job.sh <tag, commit or refs/pr/N>
set -euo pipefail
REVISION="${1:?give the version to check: a tag, a commit or refs/pr/N}"
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
pampa-corpus crosscheck --folder "$WORK/release" --revision "$REVISION" --embeddings
