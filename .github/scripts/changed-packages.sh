#!/usr/bin/env bash
# changed-packages.sh FILE...: print, as a JSON list, the packages whose checks a change to FILE... must run
# (packages-of.sh has the rules).
set -euo pipefail
# shellcheck source-path=SCRIPTDIR
source "$(dirname "$0")/packages-of.sh"
selected=()
for file in "$@"; do
  packages_of "$file"
  selected+=("${PACKAGES_OF[@]}")
done
printf '%s\n' "${selected[@]}" | sort -u | sed '/^$/d' | jq -Rsc 'split("\n") | map(select(length > 0))'
