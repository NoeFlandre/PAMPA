#!/usr/bin/env bash
# OAR CPU job, on any site: label files of the corpus' polygons with ESA WorldCover 2021 and copy them to the
# home site's ~/gr-wc-corpus/<REVISION>. PARTS names the files of polygons/shapes/ (space-separated), REVISION
# the corpus commit to read. GDAL's block cache is capped per process. The map is read over HTTP from ESA's
# public bucket, so the job is bound by the network: it runs two processes per core. Files already there are skipped, so a job can be submitted again. The home site then
# runs publish-corpus-labels --labels worldcover.
#   oarsub -q abaca -p gpu_count=0 -l nodes=1,walltime=4:00 -n gr-wc-corpus \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err \
#     "PARTS='polygons/shapes/train-00000-of-00015.parquet' REVISION=<sha> bash gr-eval/code/scripts/g5k/label_corpus_worldcover.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
: "${PARTS:?set PARTS to files of polygons/shapes/}" "${REVISION:?set REVISION to the corpus commit}"
B="/tmp/gr-wc-corpus-$OAR_JOB_ID"
mkdir -p "$B/out"
trap 'rm -rf "$B"' EXIT
export HF_HOME="$B/hf" GDAL_DISABLE_READDIR_ON_OPEN=EMPTY_DIR CPL_VSIL_CURL_ALLOWED_EXTENSIONS=.tif \
  GDAL_HTTP_MAX_RETRY=8 GDAL_HTTP_RETRY_DELAY=5 VSI_CACHE=TRUE GDAL_CACHEMAX=256
start_image
HOME_OUT="gr-wc-corpus/$REVISION"
at_home() {
  ssh -o ConnectTimeout=20 "$HOME_SITE.grid5000.fr" "$@"
}
at_home mkdir -p "$HOME_OUT"
done_files="$(at_home ls "$HOME_OUT")"
for part in $PARTS; do
  name="$(basename "$part")"
  if grep -qxF "$name" <<< "$done_files"; then echo "$name done already"; continue; fi
  pampa-assessment label-corpus-worldcover --part "$part" --revision "$REVISION" --out "$B/out" \
    --workers "$((2 * $(nproc)))"
  rsync -a -e "ssh -o ConnectTimeout=20" "$B/out/$name" "$HOME_SITE.grid5000.fr:$HOME_OUT/"
  echo "copied $name"
done
echo "LABELLED $PARTS"
