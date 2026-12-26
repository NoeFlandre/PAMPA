# shellcheck shell=bash
# Read by every bash of a job that a test kills at a shell command (Cluster.run, kill_at): the whole job dies
# just before the first command that holds $REHEARSAL_KILL_AT.
set -o functrace
trap 'if [[ "$BASH_COMMAND" == *"$REHEARSAL_KILL_AT"* ]]; then kill -KILL 0; fi' DEBUG
