#!/usr/bin/env bash
# Tests of changed-packages.sh: run `bash .github/scripts/test-changed-packages.sh` (make workflows does).
set -euo pipefail
script="$(dirname "$0")/changed-packages.sh"
failures=0
expect() {
  local want="$1"; shift
  local got; got="$(bash "$script" "$@")"
  if [ "$got" != "$want" ]; then echo "FAIL changed-packages.sh $*: got $got, want $want"; failures=$((failures + 1)); fi
}
all='["assessment","common","corpus","photos"]'
expect '[]'
expect '["corpus"]' packages/corpus/src/pampa_corpus/cli.py
expect '["assessment","photos"]' packages/photos/README.md packages/assessment/Makefile packages/photos/x
# common: what the other packages install, link to or inherit runs every package, the rest runs common alone
expect "$all" packages/common/src/pampa_common/retry.py
expect "$all" packages/common/shared/image.sh
expect "$all" packages/common/mkdocs.base.yml
expect "$all" packages/common/a-new-file
expect "$all" packages/corpus/a packages/common/pyproject.toml
expect '["common"]' packages/common/tests/test_retry.py packages/common/uv.lock packages/common/docs/index.md
expect '["common","corpus"]' packages/common/tools/hero/hero.mjs packages/corpus/a
expect '["common","corpus"]' packages/common/scripts/dispatch_job.sh
expect '["common","corpus","photos"]' packages/common/tools/visitors/crowd.py
# files that no package reads: the `repository` job of ci.yml checks them on every change
expect '[]' README.md PROVENANCE.md docs/index.html figures/preprint/build.py Makefile .github/workflows/audit.yml
expect '[]' .github/workflows/setups.yml .github/scripts/library-range.sh .github/scripts/other-times.sh
expect '[]' engines/environments.json engines/test_assessment.py
expect '[]' biome.json package.json package-lock.json tsconfig.json
expect '["photos"]' README.md packages/photos/src/a.py
expect '["corpus"]' .github/workflows/image.yml
# anything else runs every package
expect "$all" .github/workflows/ci.yml
expect "$all" .github/workflows/a-new-workflow.yml
expect "$all" .github/scripts/changed-packages.sh README.md
expect "$all" packages/package.mk
expect "$all" packages/ruff.toml
expect "$all" a-new-file

# Every link of a package to a file of common must run that package too.
cd "$(dirname "$0")/../.."
while read -r link; do
  target="$(realpath --relative-to=. "$link")"
  package="${link#packages/}" package="${package%%/*}"
  bash .github/scripts/changed-packages.sh "$target" | jq -e --arg package "$package" 'index($package) != null' > /dev/null ||
    { echo "FAIL changed-packages.sh: $target does not run $package, which links to it"; failures=$((failures + 1)); }
done < <(git ls-files -s packages | sed -n 's/^120000 [^\t]*\t//p')

[ "$failures" -eq 0 ] && echo "changed-packages.sh: all tests pass"
exit "$failures"
