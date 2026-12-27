#!/usr/bin/env bash
# The launcher of a labelling run: pampa-assessment dispatch, in a chain of 12-hour Abaca CPU jobs. Each job first
# queues the next one, which starts when it ends for any reason (pampa_common.dispatch.relay). Start it from the
# frontend of the home site (sites.sh). It does nothing when one is there already:
#   bash gr-eval/code/scripts/g5k/dispatch.sh start
# For another pool root, set GR_ROOT=<folder> in front of the command: each root has its own launcher and workers.
# `run` is what each job runs, and `work` what `run` does once the next job is queued.
# A root holding a HOLD file is scored but not published when its items are in: its other experiments run first,
# and one publish then uploads all of them.
set -euo pipefail
ACTION="${1:?usage: dispatch.sh start|run|work}"
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
FOLDER="${ROOT#"$HOME"/}"
NAME="pampa-assessment-$FOLDER"

if [ "$ACTION" != work ]; then
  PYTHONPATH="$(cd -P "$CODE" && cd ../common/src && pwd)${PYTHONPATH:+:$PYTHONPATH}"
  export PYTHONPATH
  exec python3 -m pampa_common.dispatch.relay "$ACTION" "$NAME" --logs pampa-logs/PAMPA-Assessment \
    --script "GR_ROOT=$FOLDER bash $CODE/scripts/g5k/dispatch.sh run" -- bash "$CODE/scripts/g5k/dispatch.sh" work
fi

if [ -e "$ROOT/PUBLISHED" ] || [ -e "$ROOT/COLLECTED" ]; then echo "$FOLDER: already done"; exit 0; fi
start_image
PUBLISH=--publish
if [ -e "$ROOT/HOLD" ]; then PUBLISH=--no-publish; fi
pampa-assessment dispatch --root "$ROOT" --name "$NAME" --budget-minutes 690 "$PUBLISH"
