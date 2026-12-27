#!/usr/bin/env bash
# CPU job: check the translation benchmark's test sets against its published segments, and plan the reruns
# of every model in the benchmark's bucket (pampa_corpus.translation_benchmark.jobs).
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus benchmark-plan --work "$WORK/scratch"
