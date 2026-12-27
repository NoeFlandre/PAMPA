#!/usr/bin/env bash
# CPU job: count and draw the polygons of every Geofabrik extract per H3 cell from the cells of
# geofabrik_count_job.sh (CELLS, default ~/geofabrik-cells, all 386 extracts gathered on this site), and open a
# pull request that adds the map and the counts to the extracts dataset (assets/polygons_map.png and
# assets/polygons_per_cell.parquet). Stops if the polygons are not POLYGONS, the number of the published map.
# Needs about 4 GB of memory.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=1:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "bash ~/pampa-src/scripts/g5k/geofabrik_map_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
CELLS="${CELLS:-$HOME/geofabrik-cells}"
POLYGONS="${POLYGONS:-846079346}"
[ "$(ls "$CELLS"/*.parquet | wc -l)" -eq 386 ] || { echo "expected 386 extracts in $CELLS" >&2; exit 1; }
pampa-corpus geofabrik-map --folder "$CELLS" --out "$WORK/polygons_map.png" \
  --counts "$WORK/polygons_per_cell.parquet" --expect "$POLYGONS" --publish
