#!/usr/bin/env bash
# CPU job: rebuild the whole Corpus from the 386 raw extracts and compare it with a version (status 1 if a polygon or a
# sentence is not as published). Everything stays in /tmp (about 150 GB) and nothing is written to the Hub. A job that
# dies starts from nothing again. CARRIED (80) is how many texts are known to have no polygon in the extracts.
# Its log tells the memory and the disk it took.
# Usage: [CARRIED=80] [WORKERS=4] rebuild_check_job.sh <tag, commit or refs/pr/N>
set -euo pipefail
REVISION="${1:?give the version to compare with: a tag, a commit or refs/pr/N}"
source "$(dirname "$0")/env.sh"
df -h /tmp | tail -1
in_image python -m pampa_common.watch -- pampa-corpus rebuild-check --revision "$REVISION" \
  --carried "${CARRIED:-80}" --workers "${WORKERS:-4}" --work "$WORK/rebuild"
echo "used in /tmp: $(du -sh "$WORK" | cut -f1)"
