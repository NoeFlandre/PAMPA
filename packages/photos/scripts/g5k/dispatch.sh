#!/usr/bin/env bash
# The launcher of the caption workers: python -m pampa_photos dispatch, in a chain of 12-hour Abaca CPU jobs. Each
# job first queues the next one, which starts when it ends for any reason (pampa_common.dispatch.relay). Start it
# from the Nancy frontend. It does nothing when one is there already:
#   bash pampa/scripts/g5k/dispatch.sh start
# `run` is what each job runs, and `work` what `run` does once the next job is queued.
# A trial, to test the jobs: while ~/pampa-work/TRIAL holds a line "MODEL SHARD SHARD...", only these shards run,
# published or not. Their captions stay in ~/pampa-work/trial/MODEL, and nothing is written to the Hub.
set -euo pipefail
ACTION="${1:?usage: dispatch.sh start|run|work}"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
LOGS="pampa-logs/PAMPA-Photos"

if [ "$ACTION" != work ]; then
    # The commit that names the workers' images: the last one that touched this package or common, as CI tags
    # them. Read first: without it, no job is queued.
    CODE_COMMIT="$(git -C "$CODE" log -1 --format=%H -- . ../common)"
    PYTHONPATH="$(cd -P "$CODE" && cd ../common/src && pwd)${PYTHONPATH:+:$PYTHONPATH}"
    export CODE_COMMIT PYTHONPATH
    exec python3 -m pampa_common.dispatch.relay "$ACTION" pampa-photos --logs "$LOGS" \
        --script "bash $CODE/scripts/g5k/dispatch.sh run" -- bash "$CODE/scripts/g5k/dispatch.sh" work
fi

SITE="$(hostname -f | cut -d. -f2)"
WORK="$HOME/pampa-work"  # the site layout: pampa_photos/g5k/dispatch.py
BASE="/tmp/pampa-dispatch-${OAR_JOB_ID:?run as an OAR job}"
mkdir -p "$WORK" "$BASE/bin"
trap 'rm -rf "$BASE"' EXIT

curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export UV_CACHE_DIR="$BASE/uv-cache" UV_PROJECT_ENVIRONMENT="$BASE/venv" UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-system HF_HUB_DISABLE_PROGRESS_BARS=1
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_TOKEN_PATH:-$HOME/.hf_token}")}"
export HF_TOKEN
"$BASE/bin/uv" sync --project "$CODE" --frozen --no-default-groups -q
photos() { "$BASE/venv/bin/python" -m pampa_photos "$@"; }
dispatch() { photos dispatch --site "$SITE" --budget-minutes 690 --stage "$BASE/stage" "$@"; }

if [ -e "$WORK/TRIAL" ]; then
    read -r MODEL SHARDS < "$WORK/TRIAL" || true  # a last line may lack its end
    [ -n "$SHARDS" ] || { echo "$WORK/TRIAL must hold: MODEL SHARD SHARD..." >&2; exit 1; }
    dispatch --model "$MODEL" --trial "$SHARDS"
    exit
fi

# One pull request holds the whole run: the first launcher opens it, the next ones read its name here.
PULL="$WORK/pull-request"
[ -s "$PULL" ] || photos open-pr "Captions and their embeddings" > "$PULL"
PHOTOS_PR="$(cat "$PULL")"
export PHOTOS_PR
STATUS=0
dispatch --model lfm-embed || STATUS=$?
if [ "$STATUS" -eq 0 ]; then
    # Every caption is in the pull request: rebuild the dataset card there with the final counts.
    ssh -o BatchMode=yes -o ConnectTimeout=30 "$SITE.grid5000.fr" "oarsub -q abaca -n pampa-photos-card -p gpu_count=0 \
-l host=1,walltime=1:00 -O $LOGS/%jobid%.out -E $LOGS/%jobid%.err \
'PHOTOS_PR=$PHOTOS_PR bash pampa/scripts/g5k/cpu_job.sh card'"
    rm -f "$PULL"
fi
exit "$STATUS"
