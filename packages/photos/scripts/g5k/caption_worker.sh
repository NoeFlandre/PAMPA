#!/usr/bin/env bash
# One caption worker: a one-GPU job the launcher submits. Runs from the image of the captioner that CI built for
# IMAGE_COMMIT (image.sh), downloads the model into memory, and captions shards of the site's queue until the queue
# stays empty or BUDGET_MINUTES pass (python -m pampa_photos caption). Everything it writes on the node is deleted at
# the end, but the image, which the next worker on the node uses again.
#   bash pampa/scripts/g5k/caption_worker.sh BUDGET_MINUTES IMAGE_COMMIT CAPTIONER
set -euo pipefail
USAGE="usage: caption_worker.sh BUDGET_MINUTES IMAGE_COMMIT CAPTIONER"
BUDGET="${1:?$USAGE}"
IMAGE_COMMIT="${2:?$USAGE}"
NAME="${3:?$USAGE}"
JOB="${OAR_JOB_ID:?run as an OAR job}"
WORK="$HOME/pampa-work"  # the site layout: pampa_photos/g5k/dispatch.py
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# What the workers of the captioner run (pampa_photos/g5k/models.py).
read -r IMAGE_FLAVOUR SOURCE COMMAND ARG < <(PYTHONPATH="$CODE/src" python3 -m pampa_photos.g5k.models "$NAME")

LOCAL="/tmp/pampa-$JOB"
MODEL="/dev/shm/pampa-model-$JOB"
# The image takes about 10 GB on the node's disk. A node with less than 30 GB free keeps it in memory, for this job only.
if [ "$(df --output=avail -k /tmp | tail -1)" -le 31457280 ]; then
    LOCAL="/dev/shm/pampa-$JOB"
    IMAGE_CACHE="$LOCAL/images"
fi
trap 'rm -rf "$LOCAL" "$MODEL"' EXIT
mkdir -p "$LOCAL" "$MODEL"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
GPU_GB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits -i 0 | awk '{printf "%d", $1 / 1024}')

IMAGE_REPO=cr.hf.co/noeflandre/pampa-photos
# shellcheck source=image.sh
source "$CODE/scripts/g5k/image.sh"
HF_TOKEN="$(hub_token)"
export HF_TOKEN
export HF_HOME="$LOCAL/hf" HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_HIGH_PERFORMANCE=1
export VLLM_CACHE_ROOT="$LOCAL/vllm" TORCHINDUCTOR_CACHE_DIR="$LOCAL/inductor" TRITON_CACHE_DIR="$LOCAL/triton"
export XDG_CACHE_HOME="$LOCAL/xdg"
# The FlashInfer sampler compiles its kernels with nvcc, which the image lacks; vLLM falls back to torch.
export VLLM_USE_FLASHINFER_SAMPLER=0
in_image python -c "import sys, torch; sys.exit(0 if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8 else 1)" \
    || { echo "no CUDA device of compute capability 8 or more" >&2; exit 1; }
in_image hf download "${SOURCE%@*}" --revision "${SOURCE#*@}" --local-dir "$MODEL" > /dev/null
options=()
[ "$COMMAND" != caption ] || options=(--gpu-memory-gb "$GPU_GB" --code-commit "$CODE_COMMIT")
# The guard notes the shards the worker crashed on, so that the launcher can give them up.
in_image python -m pampa_common.dispatch.guard "$WORK" "$JOB" \
    python -m pampa_photos "$COMMAND" --work-dir "$WORK" --job "$JOB" --model "$ARG" \
    --model-dir "$MODEL" --budget-minutes "$BUDGET" "${options[@]}"
