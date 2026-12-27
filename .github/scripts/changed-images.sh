#!/usr/bin/env bash
# changed-images.sh USE FILE...: print, as a JSON list, the images of .github/images.json that a change to FILE...
# makes us build again. USE says what for:
#   publish  on main: any file of the package or of common, as the image is tagged with their last commit. An
#            image with `only_by_hand` is left out: only "Run workflow" publishes it
#   build    on a pull request: only the files that the image installs from
#   scan     for flaws in the system packages: only the Dockerfile. A flavour whose `same_system_as` names another
#            one has the same system packages, so it is not scanned
set -euo pipefail
use="$1"; shift
packages=()
for file in "$@"; do
  owner="${file#packages/}" owner="${owner%%/*}"
  case "$use $file" in
    "publish packages/common/"* | "publish .github/images.json" | "publish .github/workflows/image.yml") owner=all ;;
    "publish packages/"*/*) ;;
    "build packages/common/pyproject.toml" | "build packages/common/shared/check_image.py") owner=all ;;
    "build .github/images.json" | "build .github/workflows/image.yml" | "build .github/scripts/hub-login.sh") owner=all ;;
    "build packages/$owner/Dockerfile" | "build packages/$owner/Dockerfile.dockerignore") ;;
    "build packages/$owner/pyproject.toml" | "build packages/$owner/uv.lock") ;;
    "scan .github/images.json" | "scan .github/grype.yaml" | "scan .github/workflows/audit.yml") owner=all ;;
    "scan packages/$owner/Dockerfile") ;;
    *) continue ;;
  esac
  packages+=("$owner")
done
jq -c --arg use "$use" '$ARGS.positional as $packages
  | map(select(.package as $p | $packages | any(. == "all" or . == $p)))
  | if $use == "scan" then map(select(.same_system_as == null))
    elif $use == "publish" then map(select(.only_by_hand | not)) else . end' \
  "$(dirname "$0")/../images.json" --args "${packages[@]}"
