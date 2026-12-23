#!/usr/bin/env bash
# OAR CPU job on the home site: re-render each finished EUNIS run's card, then publish
# the pools and the root card in one Hub pull request.
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:40 -n gr-publish \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/publish_eunis.sh"
set -euo pipefail
for root in gr-eval gr-eval-no gr-eval-gemma; do
  GR_ROOT="$root" bash "$(dirname "${BASH_SOURCE[0]}")/run.sh" finalize
done
bash "$(dirname "${BASH_SOURCE[0]}")/compare.sh"
echo "PUBLISHED EUNIS"
