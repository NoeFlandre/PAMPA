#!/usr/bin/env bash
# OAR CPU job on the home site, run once (rerun after a model change):
#   oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/prepare.sh [llm]"
# Builds the pool, the sentence order and the legend of one labelling round
# (ROUND, default: the default round) under GR_ROOT, from the image. With `llm`, it
# also downloads the model and copies it, the order, the legend and the record to every site, for
# the LLM workers. Done steps are skipped.
# With POOL=<published pool>, the sample is the first LIMIT rows (1000) of that pool, taken from its published
# answers: a short run to compare with them (answers-check). A HOLD file keeps it from being published.
# With BROKEN=1 too, one item of that short run crashes its workers, to see the launcher give it up. The same line
# without BROKEN then repairs it.
# The model lives once in ~/gr-eval; other roots link to it.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

# A pool root other than gr-eval shares its code and model by link.
if [ "$ROOT" != "$BASE" ]; then
  mkdir -p "$BASE/model" "$ROOT"
  for d in code model; do [ -e "$ROOT/$d" ] || ln -s "$BASE/$d" "$ROOT/$d"; done
fi

B="/tmp/gr-prep-$OAR_JOB_ID"
mkdir -p "$B"
trap 'rm -rf "$B"' EXIT
export HF_HOME="$B/hf" HF_XET_HIGH_PERFORMANCE=1
start_image

setting() {
  in_image python -c "from pampa_assessment import settings; print(settings.$1)"
}

# 1. Pool, sentence order and legend of the round, under this root.
ROUND="${ROUND:-$(setting DEFAULT_ROUND)}"
if [ -n "${POOL:-}" ]; then
  [ ! -e "$ROOT/pool.parquet" ] || { echo "$ROOT holds another run: set GR_ROOT" >&2; exit 2; }
  touch "$ROOT/HOLD"
  pampa-assessment knn-root --root "$ROOT" --pool "$POOL" --limit "${LIMIT:-1000}" ${BROKEN:+--broken}
elif [ ! -s "$ROOT/pool.parquet" ]; then
  pampa-assessment prepare --root "$ROOT" --round "$ROUND"
fi
[ "${1:-}" = llm ] || { echo "prepared: pool of round $ROUND, order"; exit 0; }

# 2. LLM runs only: the model in the shared folder, then copied to every site.
MODEL_ID="$(setting MODEL_ID)"
MODEL_REV="$(setting MODEL_REVISION)"
MODEL_PRINT="$MODEL_ID@$MODEL_REV"
if [ "$(cat "$BASE/model/READY" 2>/dev/null)" != "$MODEL_PRINT" ]; then
  rm -rf "$BASE/model"
  in_image hf download "$MODEL_ID" --revision "$MODEL_REV" --local-dir "$BASE/model" \
    --exclude "assets/*" --exclude ".eval_results/*" > /dev/null
  rm -rf "$BASE/model/.cache"
  echo "$MODEL_PRINT" > "$BASE/model/READY"
fi
# Copy the shared model to every other site, and this root's
# order, legend and record (what a worker reads) next to the site's root. An unreachable site is reported, not fatal.
copy_to() {
  local site="$1.grid5000.fr" name
  name="$(basename "$ROOT")"
  rsync -a --delete -e "ssh -o ConnectTimeout=20" "$BASE/model/" "$site:gr-eval/model/" \
    && rsync -a -e "ssh -o ConnectTimeout=20" "$ROOT"/{order.parquet,legend.parquet,variant.json} "$site:$name/" \
    && ssh -o ConnectTimeout=20 "$site" "mkdir -p $name/queue $name/outbox $name/results ~/pampa-logs/PAMPA-Assessment && cd $name && for d in code model; do [ -e \$d ] || ln -s ../gr-eval/\$d \$d; done" \
    && echo "copied to $1" || echo "NOT copied to $1"
}
for site in $SITES; do
  [ "$site" = "$HOME_SITE" ] || copy_to "$site" &
done
wait
echo "prepared: pool of round $ROUND, order, model $MODEL_PRINT"
