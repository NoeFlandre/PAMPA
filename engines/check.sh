#!/usr/bin/env bash
# check.sh NAME [oldest|newest]: build the environment NAME of environments.json, then run its tests on a normal
# processor.
# The virtualenv (engines/.venv-NAME) holds what the job environment's uv.lock pins, with two changes:
# - PyTorch, vLLM and Triton come from their builds for processors, at the locked versions.
# - The CUDA libraries are left out: they only drive a GPU, and weigh several gigabytes.
# With oldest or newest, it holds that end of what pyproject.toml accepts, not the lock file's versions.
#   bash engines/check.sh corpus-jobs
set -euo pipefail
NAME="${1:?usage: check.sh NAME [oldest|newest] (a name of engines/environments.json)}"
case "${2:-locked}" in
  locked) resolution=highest ;;  # among the locked versions: one each
  oldest) resolution=lowest-direct ;;
  newest) resolution=highest ;;
  *) echo "check.sh: oldest or newest, not $2" >&2; exit 1 ;;
esac
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$ROOT/engines/.venv-$NAME"
field() { jq -er --arg name "$NAME" ".[] | select(.name == \$name) | .$1" "$ROOT/engines/environments.json"; }
PACKAGE="$(field package)" || { echo "engines/environments.json has no environment $NAME" >&2; exit 1; }
FOLDER="$(field folder)"
read -ra OPTIONS <<< "$(field options)"
read -ra TESTS <<< "$(field tests)"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

cd "$ROOT/$FOLDER"
uv export --quiet --frozen --no-dev --no-emit-project --no-emit-local --no-hashes --no-header --no-annotate "${OPTIONS[@]}" \
  > "$WORK/locked.txt"
sed -nE 's/^((nvidia|cuda)-[a-z0-9-]+)==.*/\1 ; sys_platform == "never"/p' "$WORK/locked.txt" | sort -u > "$WORK/cuda.txt"
grep -vE '^(nvidia|cuda)-|^pampa-common ' "$WORK/locked.txt" > "$WORK/constraints.txt"

indexes=()
vllm="$(sed -nE 's/^vllm==([0-9.]+).*/\1/p' "$WORK/locked.txt")"
if [ -n "$vllm" ]; then
  indexes=(--extra-index-url "https://wheels.vllm.ai/$vllm/cpu")
  # vLLM's build for processors names its Triton by address, and pins its own setuptools.
  triton="$(sed -nE "/sys_platform == '(darwin|emscripten|win32)'/d; s/^triton==([0-9.]+).*/\1/p" "$WORK/locked.txt")"
  wheel="triton-$triton+cpu-cp312-abi3-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
  sed -i -E '/^(triton|setuptools)==/d' "$WORK/constraints.txt"
  echo "triton @ https://github.com/triton-lang/triton-cpu/releases/download/v$triton/$wheel" >> "$WORK/constraints.txt"
fi
[ $# -eq 1 ] || : > "$WORK/constraints.txt"

uv venv --quiet --clear --python 3.13 "$VENV"
uv pip install --quiet --python "$VENV" -r pyproject.toml "${OPTIONS[@]}" --resolution "$resolution" \
  --constraint "$WORK/constraints.txt" --override "$WORK/cuda.txt" --torch-backend cpu "${indexes[@]}" "pytest>=9.2.0"

cd "$ROOT/engines"
# The kernels vLLM compiles fit the processor that compiled them, so they are not kept.
# A worker sometimes dies on GitHub: the log then names the processor, and the line it died on.
grep -m 1 "model name" /proc/cpuinfo || true
ENGINE="$NAME" PYTHONFAULTHANDLER=1 PYTHONPATH="$ROOT/packages/$PACKAGE/src" TRITON_CACHE_DIR="$WORK/triton" "$VENV/bin/python" -m pytest "${TESTS[@]}"
