#!/usr/bin/env bash
# GPU job: score modes on the benchmark before any repair run (pampa-corpus repair-benchmark), and time them.
# Usage: MODES="gemma4 gemma4-direct" [CUT_ONLY=1] repair_benchmark_job.sh
# Speed canary (#149): LIMIT=2000 RUNNING="64 128 256 0" [DRAFT=1] repair_benchmark_job.sh runs the first
# LIMIT items once per number of requests at once (0: SGLang's own), and logs each run's peak GPU memory.
set -euo pipefail
IMAGE_FLAVOUR=label
source "$(dirname "$0")/env.sh"
export FLASHINFER_WORKSPACE_BASE="$WORK/flashinfer"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
modes=()
for mode in ${MODES:?}; do modes+=(--mode "$mode"); done
for running in ${RUNNING:-64}; do
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -l 1 > "$WORK/memory.log" &
  sampler=$!
  pampa-corpus repair-benchmark "${modes[@]}" ${CUT_ONLY:+--cut-only} ${LIMIT:+--limit "$LIMIT"} \
    --max-running-requests "$running" ${DRAFT:+--draft} --work "$WORK/scratch"
  kill "$sampler"
  echo "running=$running draft=${DRAFT:-0} peak_gpu_memory_mib=$(sort -n "$WORK/memory.log" | tail -1)"
done
