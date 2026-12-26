#!/usr/bin/env bash
# Waits until the OAR jobs listed in $1 (space-separated ids) have all ended, then runs the rest of the command
# line. Every id must be running or waiting when this starts, so a mistyped id stops it instead of running early.
#   bash pampa/scripts/g5k/when_done.sh "7000001 7000002" bash pampa/scripts/g5k/cpu_job.sh card
set -uo pipefail
IDS="${1:?usage: when_done.sh \"JOB IDS\" COMMAND...}"
shift
active() { grep -q " [WRLH] " <<<"$(oarstat -j "$1" 2>/dev/null)"; }  # running or waiting
for id in $IDS; do
    active "$id" || { echo "job $id is not running or waiting" >&2; exit 1; }
done
for id in $IDS; do
    while active "$id"; do sleep 60; done
done
"$@"
