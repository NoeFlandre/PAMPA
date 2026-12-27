#!/usr/bin/env bash
# Tests of changed-images.sh, on the images of .github/images.json: `make workflows` runs them.
set -euo pipefail
cd "$(dirname "$0")/../.."
failures=0
# expect USE FILES WANT: the images (package/flavour) that USE needs after a change to FILES
expect() {
  local use="$1" files="$2" want="$3" got
  # shellcheck disable=SC2086  # FILES is a list
  got="$(bash .github/scripts/changed-images.sh "$use" $files | jq -r 'map("\(.package)/\(.flavour)") | join(" ")')"
  if [ "$got" != "$want" ]; then echo "FAIL changed-images.sh $use $files: got '$got', want '$want'"; failures=$((failures + 1)); fi
}
corpus="$(jq -r 'map(select(.package == "corpus") | "corpus/\(.flavour)") | join(" ")' .github/images.json)"
photos="$(jq -r 'map(select(.package == "photos") | "photos/\(.flavour)") | join(" ")' .github/images.json)"
all="$(jq -r 'map("\(.package)/\(.flavour)") | join(" ")' .github/images.json)"
systems="$(jq -r 'map(select(.same_system_as == null) | "\(.package)/\(.flavour)") | join(" ")' .github/images.json)"

# publish: each image is tagged with the last commit of its package or common, so any file of them counts. The images
# published only by hand never come out
merged="$(jq -r 'map(select(.only_by_hand | not) | "\(.package)/\(.flavour)") | join(" ")' .github/images.json)"
expect publish packages/corpus/README.md "$corpus"
expect publish packages/common/tests/test_retry.py "$merged"
expect publish "README.md packages/photos/src/a.py" "photos/jobs"
expect publish .github/images.json "$merged"
expect publish .github/workflows/image.yml "$merged"
expect publish docs/index.html ""

# build: the files that the images install from
expect build packages/corpus/uv.lock "$corpus"
expect build packages/corpus/Dockerfile.dockerignore "$corpus"
expect build "packages/photos/pyproject.toml packages/common/src/a.py packages/corpus/src/a.py README.md" "$photos"
expect build packages/common/uv.lock ""
expect build packages/photos/space/uv.lock ""
expect build packages/common/pyproject.toml "$all"
expect build packages/common/shared/check_image.py "$all"
expect build .github/images.json "$all"
expect build .github/workflows/image.yml "$all"

# scan: the system packages come from the Dockerfile alone, and flavours that share them are scanned once
expect scan packages/corpus/uv.lock ""
expect scan packages/photos/Dockerfile "photos/jobs photos/gemma"
expect scan .github/grype.yaml "$systems"
expect scan .github/images.json "$systems"
expect scan .github/workflows/audit.yml "$systems"
expect scan .github/workflows/image.yml ""

# A flavour can only leave its scan to one that is scanned.
jq -e 'def names(f): map("\(.package)/\(f)");
  (map(select(.same_system_as)) | names(.same_system_as)) - (map(select(.same_system_as | not)) | names(.flavour)) == []' \
  .github/images.json > /dev/null || { echo "FAIL images.json: same_system_as names no scanned flavour"; failures=$((failures + 1)); }

[ "$failures" -eq 0 ] && echo "changed-images.sh: all tests pass"
exit "$failures"
