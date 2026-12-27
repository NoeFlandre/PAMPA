#!/usr/bin/env bash
# The launcher of a project described by a TOML file, such as packages/corpus/configs/translate.toml. From a frontend:
#   bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start ~/pampa-src/configs/translate.toml
# submits a CPU job that runs `dispatch_job.sh run CONFIG`: it keeps GPU jobs going until the project has nothing
# left, and each launcher job queues the next (docs/dispatch.md). It installs nothing: the node's Python is enough.
# Logs: ~/pampa-logs/dispatch/<job id>.{out,err}.
set -euo pipefail
ACTION="${1:?usage: dispatch_job.sh start|run CONFIG}"
CONFIG="$(realpath -s "${2:?usage: dispatch_job.sh start|run CONFIG}")"
SCRIPT="$(realpath -s "${BASH_SOURCE[0]}")"
PYTHONPATH="$(dirname "$SCRIPT")/../src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH
exec python3 -m pampa_common.dispatch.relay "$ACTION" "$(basename "$CONFIG" .toml)" --logs pampa-logs/dispatch \
  --script "bash $SCRIPT run $CONFIG" -- python3 -m pampa_common.dispatch "$CONFIG"
