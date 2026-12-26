#!/usr/bin/env bash
# not-yet-passed.sh PACKAGES: print the packages of the JSON list PACKAGES whose checks have not passed yet on the
# same files. When the checks of a package pass, ci.yml saves an empty cache named by package-key.sh. As GitHub
# does for every cache, this trusts only those of main and of the same pull request ($GITHUB_REF). If GitHub does
# not answer, the package runs. GitHub deletes a cache after 7 days without use.
set -euo pipefail
kept=()
for package in $(jq -r '.[]' <<< "$1"); do
  key="$(bash "$(dirname "$0")/package-key.sh" "$package")"
  if gh api "repos/$GITHUB_REPOSITORY/actions/caches?key=$key&per_page=100" | jq -e --arg key "$key" \
    'any(.actions_caches[]; .key == $key and (.ref == "refs/heads/main" or .ref == env.GITHUB_REF))' > /dev/null; then
    echo "$package: these files already passed" >&2
  else
    kept+=("$package")
  fi
done
printf '%s\n' "${kept[@]}" | jq -Rsc 'split("\n") | map(select(length > 0))'
