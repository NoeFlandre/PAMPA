#!/usr/bin/env bash
# CPU job: queue the texts that pull request PR of the dataset has in texts/added, to split into sentences.
# The articles of texts/wikipedia that no release split go with them.
# Usage: PR=<pull request> split_new_plan_job.sh
set -euo pipefail
source "$(dirname "$0")/env.sh"
pampa-corpus split-new-plan --pr "${PR:?}" --work "$WORK/scratch"
