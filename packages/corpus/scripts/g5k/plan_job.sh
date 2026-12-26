#!/usr/bin/env bash
# CPU job: plan the untranslated rows of pull request PR of the dataset (GlotLID on website sentences, routing,
# deduplication).
#   oarsub -n pampa-plan -p "gpu_count=0" -l nodes=1,walltime=6:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "PR=<n> bash <code>/scripts/g5k/plan_job.sh"
set -euo pipefail
source "$(dirname "$0")/env.sh"
# shellcheck disable=SC2086  # $UNITS is a space-separated list: one --unit per word
pampa-corpus translate-plan --scratch "$WORK/scratch" --workers "${WORKERS:-$(( $(nproc) / 4 ))}" ${UNITS:+$(printf -- '--unit %s ' $UNITS)} --pr "${PR:?}"
