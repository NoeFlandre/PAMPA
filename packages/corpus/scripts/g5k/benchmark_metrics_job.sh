#!/usr/bin/env bash
# GPU job: COMET-22 and MetricX-24 for the translation benchmark's new rows that have none yet.
# Usage: [MODEL=<model folder>] [BATCH=40] benchmark_metrics_job.sh
# The metrics run from ../translation_metrics.py in its own locked environment (uv, Python 3.12, in the job's
# scratch space): their libraries pin versions the package's image cannot share. Shards go BATCH at a time,
# each batch uploaded once scored, so a job that runs out of time keeps what it finished.
set -euo pipefail
source "$(dirname "$0")/env.sh"
curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$WORK/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$WORK/bin:$PATH" UV_CACHE_DIR="$WORK/uv" UV_PYTHON_INSTALL_DIR="$WORK/python"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
pampa-corpus benchmark-fetch results "$WORK/in" ${MODEL:+--model "$MODEL"} > "$WORK/files"
[ -s "$WORK/files" ] || { echo "nothing to score"; exit 0; }
split -l "${BATCH:-40}" "$WORK/files" "$WORK/batch."
for batch in "$WORK"/batch.*; do
  rm -rf "$WORK/todo" "$WORK/out"
  while read -r shard; do
    mkdir -p "$(dirname "$WORK/todo/${shard#"$WORK/in/results/"}")"
    mv "$shard" "$WORK/todo/${shard#"$WORK/in/results/"}"
  done < "$batch"
  uv run --locked --script "$SRC/scripts/translation_metrics.py" "$WORK/todo" "$WORK/out"
  pampa-corpus benchmark-put "$WORK/out" scored
done
