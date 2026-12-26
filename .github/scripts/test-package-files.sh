#!/usr/bin/env bash
# Checks that the files of the four packages agree with each other. `make workflows` runs it.
# - One version, X.Y.Z, in pyproject.toml, the package's __init__.py and CITATION.cff.
# - The Corpus and Photos job scripts that download from the Hub (they set HF_HOME) use Xet's
#   high-performance mode: on 1.2 GB, 103 to 124 MB/s by default and 155 MB/s with it. Xet checks every
#   chunk's hash, so the files are the same.
# - The code that the coverage skips is the code listed in not-covered.txt, each file with its reason.
set -euo pipefail
cd "$(dirname "$0")/../../packages"
failures=0
fail() { echo "FAIL $*"; failures=$((failures + 1)); }
for package in assessment common corpus photos; do
  version="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$package/pyproject.toml" | head -1)"
  [[ "$version" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail "$package: version '$version' is not X.Y.Z"
  grep -qx "__version__ = \"$version\"" "$package/src/pampa_$package/__init__.py" ||
    fail "$package: __init__.py does not say $version"
  grep -qx "version: \"$version\"" "$package/CITATION.cff" || fail "$package: CITATION.cff does not cite $version"
done
downloads=0
for script in corpus/scripts/g5k/*.sh photos/scripts/g5k/*.sh; do
  grep -q "HF_HOME=" "$script" || continue
  downloads=$((downloads + 1))
  grep -q "HF_XET_HIGH_PERFORMANCE=1" "$script" || fail "$script downloads from the Hub without HF_XET_HIGH_PERFORMANCE=1"
done
[ "$downloads" -gt 0 ] || fail "no job script sets HF_HOME, so the Xet check finds nothing"
listed="$(sed '/^#/d' ../.github/scripts/not-covered.txt | cut -d' ' -f1,2 | sort)"
skipped="$({
  git grep -c 'pragma: no cover' -- '*.py' | tr ':' ' '
  for package in assessment common corpus photos; do
    sed -n 's/^omit = \[\(.*\)\]$/\1/p' "$package/pyproject.toml" | grep -o '[^", ]*' | sed "s#.*#$package/& all#" || true
  done
} | sort)"
[ "$listed" = "$skipped" ] || fail "the coverage skips other code (>) than not-covered.txt lists (<):
$(diff <(echo "$listed") <(echo "$skipped") || true)"
[ "$failures" -eq 0 ] && echo "package files: all checks pass"
exit "$failures"
