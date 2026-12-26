#!/usr/bin/env bash
# Starts the caption dispatcher, from the Nancy frontend, unless one is already running or waiting.
#   bash pampa/scripts/g5k/start.sh
set -euo pipefail
cd "$HOME"
mkdir -p pampa-logs/PAMPA-Photos
if oarstat -u -J | python3 -c 'import json, sys; sys.exit(not any(j["name"] == "gdisp" for j in json.load(sys.stdin).values()))' 2>/dev/null; then
    echo "a dispatcher is already running or waiting:" && oarstat -u | grep gdisp
    exit 0
fi
COMMAND="$(PYTHONPATH=pampa/src python3 -m pampa_photos.g5k.oar)"  # apart from eval, which would hide a failure
eval "$COMMAND"
