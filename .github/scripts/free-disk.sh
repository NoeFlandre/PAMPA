#!/usr/bin/env bash
# Delete the runner's preinstalled toolchains, which no job here uses, when less than MIN_GB is free on /.
# Deleting them takes 40 to 200 seconds, and most runners now start with enough space without it.
#   free-disk.sh MIN_GB
set -euo pipefail

min_gb="$1"
free_gb="$(($(df --output=avail -k / | tail -n 1) / 1024 / 1024))"
if [ "$free_gb" -lt "$min_gb" ]; then
  sudo rm -rf /usr/share/dotnet /usr/local/lib/android /opt/ghc /opt/hostedtoolcache/CodeQL
fi
df -h /
