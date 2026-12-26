#!/usr/bin/env bash
# The dispatcher job: python -m pampa_photos dispatch, in an Abaca CPU job of 12 hours. It first queues its
# successor (oarsub -a), which starts when this job ends for any reason, so the dispatcher outlives its own
# walltime and crashes without anyone watching. Start the first one from the Nancy frontend:
#   bash pampa/scripts/g5k/start.sh
# The successor is cancelled when the dispatcher exits 0 (every caption is in the pull request; a CPU job then rebuilds
# the dataset card) or 4 (an older dispatcher runs), and after 5 crashes in a row within 10 minutes of their start.
set -uo pipefail
cd "$HOME" || exit 1
JOB="${OAR_JOB_ID:?run as an OAR job}"
SITE="$(hostname -f | cut -d. -f2)"
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK="$HOME/pampa-work"  # the site layout: pampa_photos/g5k/dispatch.py
FAILS="$WORK/dispatch-failures"
BASE="/tmp/pampa-dispatch-$JOB"
mkdir -p "$HOME/pampa-logs/PAMPA-Photos" "$WORK" "$BASE/bin"
trap 'rm -rf "$BASE"' EXIT
frontend() { ssh -o BatchMode=yes -o ConnectTimeout=30 "$SITE.grid5000.fr" "$@"; }

NEXT_COMMAND="$(PYTHONPATH="$CODE/src" python3 -m pampa_photos.g5k.oar "$JOB")"
NEXT="$(frontend "$NEXT_COMMAND" | sed -n 's/^OAR_JOB_ID=//p')"
echo "dispatcher $JOB on $(hostname), successor ${NEXT:-none}: $(date)"

curl -LsSf https://astral.sh/uv/0.11.32/install.sh | env UV_INSTALL_DIR="$BASE/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export UV_CACHE_DIR="$BASE/uv-cache" UV_PROJECT_ENVIRONMENT="$BASE/venv" UV_LINK_MODE=copy
export UV_PYTHON_PREFERENCE=only-system HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONPATH="$CODE/src"
HF_TOKEN="${HF_TOKEN:-$(cat "${HF_TOKEN_PATH:-$HOME/.hf_token}")}"
export HF_TOKEN
CODE_COMMIT="$(git -C "$CODE" rev-parse HEAD)"  # the workers name it in the tables they write
export CODE_COMMIT
"$BASE/bin/uv" sync --project "$CODE" --frozen --no-default-groups -q

START=$(date +%s)
# One pull request holds the whole run: the first dispatcher opens it, the next ones read its name here.
PULL="$WORK/pull-request"
[ -s "$PULL" ] || "$BASE/venv/bin/python" -m pampa_photos open-pr "Captions and their embeddings" > "$PULL"
if [ -s "$PULL" ]; then
    PHOTOS_PR="$(cat "$PULL")"
    export PHOTOS_PR
    "$BASE/venv/bin/python" -m pampa_photos dispatch --site "$SITE" --job-id "$JOB" --budget-minutes 690 \
        --model lfm-embed --abaca-only --stage "$BASE/stage"
    STATUS=$?
else
    STATUS=1
fi
echo "dispatcher $JOB stopped with status $STATUS: $(date)"
case "$STATUS" in
    0)
        rm -f "$FAILS" "$PULL"
        [ -n "$NEXT" ] && frontend oardel "$NEXT"
        # Every caption is in the pull request: rebuild the dataset card there with the final counts.
        frontend "oarsub -q abaca -n gcard -p gpu_count=0 -l host=1,walltime=1:00 -O pampa-logs/PAMPA-Photos/%jobid%.out -E pampa-logs/PAMPA-Photos/%jobid%.err 'PHOTOS_PR=$PHOTOS_PR bash pampa/scripts/g5k/cpu_job.sh card'"
        ;;
    4) rm -f "$FAILS"; [ -n "$NEXT" ] && frontend oardel "$NEXT" ;;
    3) rm -f "$FAILS" ;;
    *)
        if [ $(($(date +%s) - START)) -lt 600 ]; then
            COUNT=$(($(cat "$FAILS" 2>/dev/null || echo 0) + 1))
            echo "$COUNT" > "$FAILS"
            if [ "$COUNT" -ge 5 ] && [ -n "$NEXT" ]; then frontend oardel "$NEXT"; fi
        else
            rm -f "$FAILS"
        fi
        ;;
esac
exit 0
