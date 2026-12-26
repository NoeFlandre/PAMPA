#!/usr/bin/env bash
# CPU job: draw the polygons of every Geofabrik extract per H3 cell from the cells of geofabrik_count_job.sh
# (CELLS, default ~/geofabrik-cells, all 386 extracts gathered on this site), and open a pull request that adds
# the map to the extracts dataset as assets/polygons_map.png. Needs about 40 GB of memory for the deduplication.
# Usage: oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=1:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "bash ~/pampa-src/scripts/g5k/geofabrik_map_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
CELLS="${CELLS:-$HOME/geofabrik-cells}"
[ "$(ls "$CELLS"/*.parquet | wc -l)" -eq 386 ] || { echo "expected 386 extracts in $CELLS" >&2; exit 1; }
pampa-corpus geofabrik-map --cells "$CELLS" --out "$WORK/polygons_map.png"
in_image hf upload NoeFlandre/osm-geofabrik-raw-pbf-extracts "$WORK/polygons_map.png" assets/polygons_map.png \
  --repo-type dataset --create-pr --commit-message "Map of the polygons per H3 cell"
