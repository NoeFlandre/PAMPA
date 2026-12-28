#!/usr/bin/env bash
# CPU job, once every planned segment is translated and scored: join the kept and new rows of the translation
# benchmark, write its card and figure, and open a pull request of the PAMPA Corpus with them.
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus benchmark-assemble --work "$WORK/scratch" --out "$WORK/out"
