#!/usr/bin/env bash
# The launcher's `pending` command (configs/*.toml): prints the work items.
#   pending.sh COMMAND [--try-again]
set -euo pipefail
source "$(dirname "$0")/env.sh" > /dev/null
pampa-corpus "$@"
