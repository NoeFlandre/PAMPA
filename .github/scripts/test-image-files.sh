#!/usr/bin/env bash
# Tests of image-files.sh, on a small repository: `make workflows` runs them.
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/image-files.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t
cd "$work"
git init -q
mkdir -p packages/corpus
settings=packages/corpus/pyproject.toml
cat > "$settings" << 'EOF'
[project]
name = "corpus"
dependencies = ["polars"]
[build-system]
requires = ["uv_build"]
[dependency-groups]
dev = ["pytest"]
[tool.uv]
conflicts = []
[tool.ruff]
line-length = 120
EOF
git add .; git -c commit.gpgsign=false commit -qm before

# expect NAME WANT FROM TO: the files left of pyproject.toml and README.md, once FROM is TO in pyproject.toml
expect() {
  local name="$1" want="$2" got
  git show "HEAD:$settings" | sed "s/$3/$4/" > "$settings"
  git diff --quiet && { echo "FAIL image-files.sh, $name: nothing changed"; failures=$((failures + 1)); }
  git add .; git -c commit.gpgsign=false commit -qm "$name"
  got="$(printf '%s\n' "$settings" README.md | bash "$script" HEAD^1 | paste -sd ' ')"
  [ "$got" = "$want" ] || { echo "FAIL image-files.sh, $name: got '$got', want '$want'"; failures=$((failures + 1)); }
  git reset -q --hard HEAD^1
}
expect "a lint setting" README.md "= 120" "= 100"
expect "a comment" README.md "^\[tool.ruff\]" "# why\n[tool.ruff]"
expect "a new table of a check" README.md "^\[tool.ruff\]" "[tool.typos]\na = 1\n[tool.ruff]"
expect "a dependency" "$settings README.md" polars pandas
expect "the build" "$settings README.md" uv_build hatchling
expect "a dependency group" "$settings README.md" pytest mypy
expect "a setting of uv" "$settings README.md" "= \[\]$" '= [[{ extra = "a" }]]'
expect "a tool that no one listed" "$settings README.md" "^\[tool.ruff\]" "[tool.hatch]\na = 1\n[tool.ruff]"

# A pyproject.toml that is new, gone or broken counts.
left() { echo "$settings" | bash "$script" "$1" 2> /dev/null || echo failed; }
git rm -q "$settings"; git -c commit.gpgsign=false commit -qm gone
[ "$(left HEAD^1)" = "$settings" ] || { echo "FAIL image-files.sh: a deleted file is left out"; failures=$((failures + 1)); }
git revert --no-edit HEAD > /dev/null
[ "$(left HEAD^1)" = "$settings" ] || { echo "FAIL image-files.sh: a new file is left out"; failures=$((failures + 1)); }
echo "= broken" > "$settings"; git add .; git -c commit.gpgsign=false commit -qm broken
[ "$(left HEAD^1)" = "$settings" ] || { echo "FAIL image-files.sh: a broken file is left out"; failures=$((failures + 1)); }

[ "$failures" -eq 0 ] && echo "image-files.sh: all tests pass"
exit "$failures"
