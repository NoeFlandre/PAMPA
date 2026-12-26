#!/usr/bin/env bash
# The launcher's `pending` command (configs/*.toml): prints the work items.
set -euo pipefail
source "$(dirname "$0")/env.sh" > /dev/null
pampa-corpus "${1:-translate-pending}"
