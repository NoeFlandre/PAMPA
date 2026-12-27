#!/usr/bin/env bash
# The caption jobs on Grid'5000 do not use packages/common as it is here: each caption environment pins one commit
# of it (`pampa-common` in scripts/g5k/*-env/pyproject.toml). This checks the types of every module a caption
# worker loads against that older copy, so a name or a parameter it lacks fails here and not on a GPU node.
# If it fails, commit the change of packages/common to main first, then set `rev` to that commit in both
# environments and run `uv lock` in each.
set -euo pipefail
cd "$(dirname "$0")/.."

workers=$(uv run python - <<'PY'
import sys
import pampa_photos.caption, pampa_photos.caption_embed, pampa_photos.cli, pampa_photos.landscape_score
print(*(module.__file__ for name, module in sys.modules.items() if name.split(".")[0] == "pampa_photos"), sep="\n")
PY
)
mapfile -t workers <<< "$workers"

copy=$(mktemp -d)
trap 'rm -rf "$copy"' EXIT
for project in "$@"; do
  rev=$(sed -n 's/^pampa-common = .*rev = "\([0-9a-f]\{40\}\)".*/\1/p' "$project/pyproject.toml")
  [[ -n "$rev" ]] || { echo "$project: no pinned commit of pampa-common" >&2; exit 1; }
  echo "$project: pampa-common at ${rev:0:8}"
  if ! git cat-file -e "$rev^{commit}" 2>/dev/null; then
    # GitHub's checkout holds one commit: get this one alone too. A full clone stays full.
    depth=()
    if [[ "$(git rev-parse --is-shallow-repository)" == true ]]; then depth=(--depth=1); fi
    git fetch --quiet "${depth[@]}" origin "$rev"
  fi
  mkdir -p "$copy/$rev"
  git -C "$(git rev-parse --show-toplevel)" archive "$rev" packages/common/src/pampa_common | tar -x -C "$copy/$rev"
  uv run ty check --error-on-warning --extra-search-path "$copy/$rev/packages/common/src" "${workers[@]}"
done
