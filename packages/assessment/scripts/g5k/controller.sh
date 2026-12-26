#!/usr/bin/env bash
# OAR CPU job on the home site that runs the controller loop. Start it once:
#   oarsub -q abaca -p gpu_count=0 -l core=2,walltime=6:00 -n gr-ctl \
#     -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err "bash gr-eval/code/scripts/g5k/controller.sh"
# For another pool root, set GR_ROOT=<folder> in front of the command (see the runbook).
# At start it queues exactly one successor (-a), which starts when this job ends
# for any reason. Guards: an older running controller wins; nothing runs once
# the results are published (or collected) or after three fast failures in a row.
# A root holding a HOLD file is scored but not published when its items are in:
# its other experiments run first, and one publish then uploads all of them.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
FRONTEND="$HOME_SITE.grid5000.fr"
STRIKES_FILE="$ROOT/controller.strikes"
# One controller per pool root: the job name and the successor's root follow GR_ROOT.
NAME="gr-ctl${GR_ROOT:+-$GR_ROOT}"

older="$(ssh "$FRONTEND" oarstat -u -J | CTL_NAME="$NAME" python3 -c '
import json, os, sys
me = int(os.environ["OAR_JOB_ID"])
jobs = json.load(sys.stdin)
print(" ".join(k for k, v in jobs.items()
               if v.get("name") == os.environ["CTL_NAME"]
               and v.get("state") == "Running" and int(k) < me))
')"
if [ -n "$older" ]; then echo "controller $older is running; leaving"; exit 0; fi
if [ -e "$ROOT/PUBLISHED" ] || [ -e "$ROOT/COLLECTED" ]; then echo "already done; leaving"; exit 0; fi
if [ "$(cat "$STRIKES_FILE" 2>/dev/null || echo 0)" -ge 3 ]; then
  echo "three fast failures in a row; fix and remove $STRIKES_FILE"; exit 1
fi

SUCCESSOR="$(ssh "$FRONTEND" oarsub -q abaca -p gpu_count=0 -l core=2,walltime=6:00 -n "$NAME" \
  -a "$OAR_JOB_ID" -O "pampa-logs/PAMPA-Assessment/%jobid%.out" -E "pampa-logs/PAMPA-Assessment/%jobid%.err" \
  "'GR_ROOT=${GR_ROOT:-} bash ${GR_ROOT:-gr-eval}/code/scripts/g5k/controller.sh'" | sed -n 's/^OAR_JOB_ID=//p')"
echo "successor $SUCCESSOR"

# Whatever stops the job counts, a missing image included: its successor would stop on it too.
STARTED=$SECONDS
count_strikes() {
  if [ "$1" -ne 0 ] && [ $((SECONDS - STARTED)) -lt 300 ]; then
    echo $(( $(cat "$STRIKES_FILE" 2>/dev/null || echo 0) + 1 )) > "$STRIKES_FILE"
  else
    rm -f "$STRIKES_FILE"
  fi
}
trap 'count_strikes $?' EXIT
start_image

PUBLISH=--publish
if [ -e "$ROOT/HOLD" ]; then PUBLISH=--no-publish; fi
pampa-assessment control --root "$ROOT" --hours 5.5 "$PUBLISH"
if { [ -e "$ROOT/PUBLISHED" ] || [ -e "$ROOT/COLLECTED" ]; } && [ -n "$SUCCESSOR" ]; then
  # shellcheck disable=SC2029  # $SUCCESSOR is this job's value, expanded here on purpose
  ssh "$FRONTEND" oardel "$SUCCESSOR" || true
fi
