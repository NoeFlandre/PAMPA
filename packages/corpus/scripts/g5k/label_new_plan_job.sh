#!/usr/bin/env bash
# CPU job: queue the texts of pull request PR of the dataset that a model has not labelled yet.
# Usage: PR=<pull request> label_new_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus label-new-plan --pr "${PR:?}" --work "$WORK/scratch"
