#!/usr/bin/env bash
# OAR CPU job on abaca: `make check` (lint, types, tests, CRAP, strict docs) on a copy of the deployed repository
# (the whole clone, since the package depends on packages/common by path; ~/gr-eval/code is a link into it).
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:40 -n gr-check \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/check.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
UV_VERSION=0.11.32
B="/tmp/gr-check-$OAR_JOB_ID"
mkdir -p "$B/bin"
trap 'rm -rf "$B"' EXIT
curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
  | env UV_INSTALL_DIR="$B/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$B/bin:$PATH" UV_CACHE_DIR="$B/cache" UV_LINK_MODE=copy \
  UV_PYTHON_PREFERENCE=only-system UV_PYTHON=3.13 UV_PROJECT_ENVIRONMENT="$B/venv"
cp -R "$(cd -P "$CODE/../.." && pwd)" "$B/repo"
cd "$B/repo/packages/assessment"
uv sync --frozen --group dev --python 3.13 -q
make check
echo "ALL CHECKS PASSED"
