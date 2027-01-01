#!/bin/bash
# bash run.sh start | stop | status | limit GB. "start" goes on where the last run stopped.
cd "$(dirname "$0")" || exit 1
export UV_CACHE_DIR=$PWD/uv UV_PYTHON_INSTALL_DIR=$PWD/py HF_HOME=$PWD/hf HF_TOKEN_PATH=$HOME/.cache/huggingface/token
export HF_XET_CACHE=$PWD/hf/xet HF_XET_CHUNK_CACHE_SIZE_BYTES=0 HF_HUB_DISABLE_PROGRESS_BARS=1 TMPDIR=$PWD/tmp UV_LINK_MODE=hardlink
export PYTORCH_ENABLE_MPS_FALLBACK=0
PY=$PWD/code/packages/corpus/.venv/bin/python
mkdir -p tmp
running() { [ -f pid ] && kill -0 "$(cat pid)" 2>/dev/null; }
case "$1" in
  setup)
    [ -d code ] || git clone -q --no-checkout https://github.com/NoeFlandre/PAMPA code
    git -C code checkout -q faf73b12c565c59b2767a58d14405d666d640842
    uv sync --project code/packages/corpus --frozen --no-dev --extra embed --python 3.13 ;;
  once) shift; caffeinate -i "$PY" mac_embed.py "$@" ;;
  start)
    running && { echo "already running"; exit 0; }
    rm -f STOP
    # in a session of its own, so that it goes on when the terminal closes
    "$PY" - <<'END'
import subprocess, sys
log = open("run.log", "ab")
run = ["caffeinate", "-is", sys.executable, "-u", "mac_embed.py", "plan", "work"]
open("pid", "w").write(str(subprocess.Popen(run, stdin=subprocess.DEVNULL, stdout=log, stderr=log, start_new_session=True).pid))
END
    echo started ;;
  limit) echo "$2" > limit; echo "may move $2 GB in all" ;;
  stop) touch STOP; echo "stops after the part in progress (about 5 minutes)" ;;
  status) running && echo running || echo "not running"; tail -3 run.log; echo "bytes moved: $(cat traffic)"; du -sh . ;;
esac
