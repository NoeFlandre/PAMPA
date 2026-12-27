#!/usr/bin/env bash
# OAR CPU job on the home site, after both pools are finished and finalized:
# sends the land-use pools (LFM yes and no, Gemma yes) in one Hub pull request. The root card is not touched.
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:30 -n gr-compare \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/compare.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
start_image
pampa-assessment \
  publish-comparison --root "$HOME/gr-eval" --root "$HOME/gr-eval-no" --root "$HOME/gr-eval-gemma"
