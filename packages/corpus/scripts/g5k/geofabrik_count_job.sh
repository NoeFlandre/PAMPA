#!/usr/bin/env bash
# CPU job: the H3 cell of every polygon in WORKERS shares of the Geofabrik extracts, shares FIRST to
# FIRST+WORKERS-1 of SHARDS, one `pampa-corpus geofabrik-count` each, side by side. The cells go to
# OUT (default ~/geofabrik-cells, about 1.1 GB for all 386 extracts); an extract already there is skipped, so a
# job can be submitted again. Each share downloads one extract at a time into node-local /tmp.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=4:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "FIRST=0 WORKERS=16 SHARDS=64 bash ~/pampa-src/scripts/g5k/geofabrik_count_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
: "${FIRST:?}" "${WORKERS:?}" "${SHARDS:?}"
OUT="${OUT:-$HOME/geofabrik-cells}"
pids=()
for shard in $(seq "$FIRST" $((FIRST + WORKERS - 1))); do
  pampa-corpus geofabrik-count --out "$OUT" --shard "$shard" --shards "$SHARDS" --work "$WORK/pbf-$shard" &
  pids+=($!)
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
ls "$OUT" | wc -l
exit "$status"
