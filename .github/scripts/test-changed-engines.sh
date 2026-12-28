#!/usr/bin/env bash
# Tests of changed-engines.sh, on engines/environments.json: `make workflows` runs them.
set -euo pipefail
cd "$(dirname "$0")/../.."
failures=0
# expect WANT FILE...: the environments, all packages together, that a change to FILE... runs
expect() {
  local want="$1"; shift
  local got; got="$(bash .github/scripts/changed-engines.sh "$@" | jq -r 'map(.engines) | join(" ")')"
  if [ "$got" != "$want" ]; then echo "FAIL changed-engines.sh $*: got '$got', want '$want'"; failures=$((failures + 1)); fi
}
all="assessment corpus-jobs corpus-vllm corpus-label photos-embed photos-gemma photos-lfm"
expect "$all" --all
expect ""
expect "" README.md packages/corpus/src/pampa_corpus/cli.py packages/common/uv.lock engines/README.md
# the locked libraries
expect "corpus-jobs corpus-vllm corpus-label" packages/corpus/uv.lock
expect "photos-embed photos-gemma photos-lfm" packages/photos/uv.lock
expect "photos-embed photos-gemma photos-lfm" packages/photos/pyproject.toml
# the code that uses them
expect "photos-gemma photos-lfm" packages/photos/src/pampa_photos/caption/worker.py
expect "assessment corpus-jobs" packages/corpus/src/pampa_corpus/embedding.py packages/assessment/src/pampa_assessment/neighbours/search.py
# the checks themselves
expect "photos-embed photos-lfm" engines/test_photos_embeddings.py
expect "$all" engines/tiny_models.py
expect "$all" .github/scripts/changed-engines.sh
expect "$all" .github/workflows/ci.yml

# One job per package.
jobs="$(bash .github/scripts/changed-engines.sh --all | jq -r 'map(.package) | join(" ")')"
[ "$jobs" = "assessment corpus photos" ] || { echo "FAIL changed-engines.sh: jobs '$jobs'"; failures=$((failures + 1)); }

# A renamed file must not leave an environment without its rule.
while read -r file; do
  [ -f "$file" ] || { echo "FAIL environments.json: $file does not exist"; failures=$((failures + 1)); }
done < <(jq -r '.[] | (.folder + "/uv.lock"), "packages/\(.package)/src/pampa_\(.package)/\(.code | split(" ")[])", "engines/\(.tests | split(" ")[])"' engines/environments.json)

[ "$failures" -eq 0 ] && echo "changed-engines.sh: all tests pass"
exit "$failures"
