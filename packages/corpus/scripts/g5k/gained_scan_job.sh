#!/usr/bin/env bash
# CPU job: the places that the shared rule adds, in WORKERS shares of the Geofabrik extracts, shares FIRST to
# FIRST+WORKERS-1 of SHARDS, side by side. The tables go to OUT (default ~/gained). An extract already there is
# skipped, so a job can be submitted again. Each share downloads one extract at a time into node-local /tmp.
# Usage: FIRST=0 WORKERS=8 SHARDS=8 gained_scan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${FIRST:?}" "${WORKERS:?}" "${SHARDS:?}"
OUT="${OUT:-$HOME/gained}"
pids=()
for shard in $(seq "$FIRST" $((FIRST + WORKERS - 1))); do
  pampa-corpus gained-scan --out "$OUT" --part "$shard/$SHARDS" --work "$WORK/pbf-$shard" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
find "$OUT/done" -name '*.parquet' | wc -l
exit "$status"
