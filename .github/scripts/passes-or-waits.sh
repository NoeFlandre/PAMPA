#!/usr/bin/env bash
# passes-or-waits.sh FILES FOLDER COMMAND...: run COMMAND, a check of the Hub, in FOLDER. When it fails, run it again
# on each open pull request that changes one of FILES, a regular expression of whole paths. If it passes there, the
# dataset is ahead of main and only the merge is missing: print a warning that names the pull request, and pass.
# The oldest goes first, as a later one can be built on it. The code of another repository never runs.
set -euo pipefail
files="$1" folder="$2"; shift 2
(cd "$folder" && "$@") && exit 0

pulls="repos/$GITHUB_REPOSITORY/pulls"
copy="$(mktemp -d)"
trap 'git worktree remove --force "$copy/code" 2> /dev/null || true; rm -rf "$copy"' EXIT
numbers="$(gh api "$pulls?state=open&direction=asc&per_page=100" |
  jq -r '.[] | select(.head.repo.full_name == env.GITHUB_REPOSITORY).number')"
for number in $numbers; do
  gh api --paginate "$pulls/$number/files?per_page=100" |
    jq -se --arg files "^($files)$" 'any(.[][]; .filename | test($files))' > /dev/null || continue
  echo "The check fails on main. The same check on pull request $number:"
  git fetch -q --depth 1 origin "pull/$number/head"
  git worktree add -q --detach "$copy/code" FETCH_HEAD
  if (cd "$copy/code/$folder" && "$@"); then
    echo "::warning title=Waiting for a merge::The check passes on pull request $number, which waits for its merge"
    exit 0
  fi
  git worktree remove --force "$copy/code"
done
exit 1
