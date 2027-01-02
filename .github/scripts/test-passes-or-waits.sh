#!/usr/bin/env bash
# Tests of passes-or-waits.sh, with a stand-in for gh and a small git repository: `make workflows` runs them.
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/passes-or-waits.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0
# The stand-in lists the pull requests of $PULLS, and the files that each one changes from $work/files-NUMBER.
mkdir "$work/bin"
cat > "$work/bin/gh" <<'GH'
#!/usr/bin/env bash
case "$*" in
  *"pulls?state=open&direction=asc"*) echo "$PULLS" ;;
  *pulls/*/files*) number="${*: -1}"; number="${number#*pulls/}"; cat "$FILES-${number%%/*}" ;;
esac
GH
chmod +x "$work/bin/gh"
export PATH="$work/bin:$PATH" FILES="$work/files" PULLS GITHUB_REPOSITORY=me/repo GIT_CONFIG_GLOBAL=/dev/null
export GIT_AUTHOR_NAME=me GIT_AUTHOR_EMAIL=me@test GIT_COMMITTER_NAME=me GIT_COMMITTER_EMAIL=me@test

# The check is `grep -qx new card/table`. It fails on main and on pull request 2, and passes on 1 and 3.
git init -q -b main "$work/origin"
cd "$work/origin"
mkdir card
for version in old new other; do
  echo "$version" > card/table
  git add card && git commit -q -m "$version"
  git tag "$version"
done
git update-ref refs/pull/1/head new
git update-ref refs/pull/2/head other
git update-ref refs/pull/3/head new
git checkout -q -B main old
git clone -q --depth 1 "file://$work/origin" "$work/clone" 2> /dev/null
echo '[{"filename": "card/table"}]' | tee "$work/files-1" > "$work/files-2"
echo '[{"filename": "docs/card/table"}]' > "$work/files-3"
cd "$work/clone"

# expect STATUS TEXT WANTED NUMBER...: with these pull requests open, the check that the table says WANTED ends
# with STATUS and prints TEXT. A NUMBER with "fork" after it comes from another repository.
expect() {
  local status="$1" text="$2" wanted="$3" number got=0 output; shift 3
  PULLS="$(for number in "$@"; do
    repo=me/repo; [[ "$number" == *fork ]] && repo=you/repo
    jq -n --argjson number "${number%fork}" --arg repo "$repo" '{$number, head: {repo: {full_name: $repo}}}'
  done | jq -s .)"
  output="$(bash "$script" 'card/table' card grep -qx "$wanted" table 2>&1)" || got=$?
  if [ "$got" -ne "$status" ] || [[ "$output" != *"$text"* ]]; then
    echo "FAIL passes-or-waits.sh: $wanted with pull requests $*: status $got and '$output', want $status and '$text'"
    failures=1
  fi
}
expect 0 '' old                        # it passes: no pull request is read
expect 1 '' new                        # it fails, and nothing is open
expect 0 '::warning' new 1             # pull request 1 repairs it
expect 0 'pull request 1' new 2 1      # 2 does not, 1 does
expect 1 '' new 2                      # 2 changes the file, and it still fails there
expect 1 '' new 3                      # 3 changes another file
expect 1 '' new 1fork                  # the code of another repository never runs
[ "$(git worktree list | wc -l)" -eq 1 ] || { echo "FAIL passes-or-waits.sh: it leaves a worktree"; failures=1; }
[ "$failures" -eq 0 ] && echo "passes-or-waits.sh: all tests pass"
exit "$failures"
