#!/usr/bin/env bash
# One caption worker: a one-GPU job the launcher submits. Unpacks the caption environment of the model on the
# node, copies the model into memory, and captions shards of the site's queue until the queue stays empty or
# BUDGET_MINUTES pass (python -m pampa_photos caption). Everything it writes on the node is deleted at the end.
#   bash pampa/scripts/g5k/caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL
set -euo pipefail
BUDGET="${1:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
COMMIT="${2:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
NAME="${3:?usage: caption_worker.sh BUDGET_MINUTES CODE_COMMIT MODEL}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
WORK="$HOME/pampa-work"  # the site layout: pampa_photos/g5k/dispatch.py
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# The site folders of the model (pampa_photos/g5k/models.py): its virtualenv and its model files.
read -r VENV MODEL_FOLDER _ _ COMMAND ARG < <(PYTHONPATH="$CODE/src" python3 -m pampa_photos.g5k.models "$NAME")
ENV="$HOME/$VENV"
# The virtualenv (about 9 GB) goes to the node's disk when it has 30 GB free, to memory otherwise.
LOCAL="/tmp/pampa-$JOB"
[ "$(df --output=avail -k /tmp | tail -1)" -gt 31457280 ] || LOCAL="/dev/shm/pampa-venv-$JOB"
MODEL="/dev/shm/pampa-model-$JOB"
trap 'rm -rf "$LOCAL" "$MODEL"' EXIT
mkdir -p "$LOCAL" "$MODEL"

zstd -q -d -c "$ENV/venv.tar.zst" | tar -C "$LOCAL" -xf -
cp -R "$HOME/$MODEL_FOLDER/." "$MODEL/"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')

HF_TOKEN="${HF_TOKEN:-$(cat "${HF_TOKEN_PATH:-$HOME/.hf_token}")}"
export HF_TOKEN CODE_COMMIT="$COMMIT"  # the tables name it in their footers
export HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
export XDG_CACHE_HOME="$LOCAL/xdg" PYTHONPATH="$CODE/src${PYTHONPATH:+:$PYTHONPATH}"
# The FlashInfer sampler compiles its kernels with nvcc, which the nodes lack; vLLM falls back to torch.
export VLLM_USE_FLASHINFER_SAMPLER=0
"$LOCAL/venv/bin/python" -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
EXTRA=""
[ "$COMMAND" = "caption" ] && EXTRA="--gpu-memory-gb $GPU_GB --code-commit $COMMIT"
# The guard notes the shards the worker crashed on, so that the launcher can give them up.
# shellcheck disable=SC2086  # $EXTRA holds zero or more options, split into words
"$LOCAL/venv/bin/python" -m pampa_common.dispatch.guard "$WORK" "$JOB" \
    "$LOCAL/venv/bin/python" -m pampa_photos "$COMMAND" --work-dir "$WORK" --job "$JOB" --model "$ARG" \
    --model-dir "$MODEL" --budget-minutes "$BUDGET" $EXTRA
