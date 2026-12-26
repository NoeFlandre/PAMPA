#!/usr/bin/env bash
# Tests of package-key.sh and not-yet-passed.sh, on a small repository and with a gh that answers from a file:
# `make workflows` runs them.
set -euo pipefail
scripts="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0
fail() { echo "FAIL $*"; failures=$((failures + 1)); }
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t
export GITHUB_REPOSITORY=me/repo GITHUB_REF=refs/pull/7/merge CACHES="$work/caches"

mkdir "$work/bin" "$work/repo"
# The answer of GitHub to "which caches start with this key": a line `KEY REF` of $CACHES each.
cat > "$work/bin/gh" << 'EOF'
#!/usr/bin/env bash
[ -f "$CACHES" ] || { echo "HTTP 500" >&2; exit 1; }
key="${2#*key=}"
grep "^${key%%&*}" "$CACHES" | jq -Rnc '{actions_caches: [inputs | split(" ") | {key: .[0], ref: .[1]}]}'
EOF
chmod +x "$work/bin/gh"
export PATH="$work/bin:$PATH"

cd "$work/repo"
git init -q
change() { mkdir -p "$(dirname "$1")"; echo "$RANDOM$RANDOM" > "$1"; git add .; git -c commit.gpgsign=false commit -qm "$1"; }
key() { bash "$scripts/package-key.sh" "$1"; }
for file in packages/{corpus,photos,common}/a packages/common/tests/a packages/package.mk README.md; do change "$file"; done

before="$(key corpus)"
[[ "$before" =~ ^passed-corpus-[0-9a-f]{64}$ ]] || fail "package-key.sh corpus: '$before'"
change README.md; change packages/photos/a; change packages/common/tests/a
[ "$(key corpus)" = "$before" ] || fail "package-key.sh: a file that corpus does not depend on changes its key"
for file in packages/corpus/a packages/common/a packages/package.mk; do
  last="$(key corpus)"; change "$file"
  [ "$(key corpus)" != "$last" ] || fail "package-key.sh: $file does not change the key of corpus"
done

expect() {
  local name="$1" want="$2" got
  got="$(bash "$scripts/not-yet-passed.sh" '["corpus","photos"]' 2> /dev/null)"
  [ "$got" = "$want" ] || fail "not-yet-passed.sh, $name: got $got, want $want"
}
: > "$CACHES"
expect "nothing passed yet" '["corpus","photos"]'
echo "$(key corpus) refs/pull/7/merge" > "$CACHES"
expect "passed in this pull request" '["photos"]'
echo "$(key photos) refs/heads/main" >> "$CACHES"
expect "passed on main too" '[]'
echo "$(key corpus) refs/pull/8/merge" > "$CACHES"
expect "passed in another pull request only" '["corpus","photos"]'
echo "$(key corpus)0 refs/heads/main" > "$CACHES"
expect "a longer key" '["corpus","photos"]'
rm "$CACHES"
expect "GitHub does not answer" '["corpus","photos"]'

[ "$failures" -eq 0 ] && echo "package-key.sh, not-yet-passed.sh: all tests pass"
exit "$failures"
