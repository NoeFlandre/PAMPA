#!/usr/bin/env bash
# live-issues.sh FOLDER: one GitHub issue for each live page that does not work, from the reports of live.py
# (packages/common/tools/visitors). Each file of FOLDER is named after its page and says what failed. It is empty
# when the page works.
#
# A page that fails opens an issue, or brings its open one up to date without notifying anyone. A page that works
# again closes its issue. Only an issue that the Live workflow opened itself is touched.
set -euo pipefail
issues="repos/$GITHUB_REPOSITORY/issues"
run="$GITHUB_SERVER_URL/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
open="$(gh api "$issues?state=open&creator=github-actions%5Bbot%5D&per_page=100")"

for report in "$1"/*.md; do
  title="$(basename "$report" .md): the live page does not work"
  number="$(jq -r --arg title "$title" '[.[] | select(.title == $title).number] | first // empty' <<< "$open")"
  if [ -s "$report" ]; then
    body="$(cat "$report")

Last failed visit: [$(date -u +%F)]($run), after several tries in 35 minutes. To make the same visit from another
machine, run \`make live\` at the root. This issue closes by itself once a daily visit works."
    if [ -n "$number" ]; then
      gh api -X PATCH "$issues/$number" -f body="$body" --silent
    else
      gh api "$issues" -f title="$title" -f body="$body" -f "labels[]=bug" --silent
    fi
  elif [ -n "$number" ]; then
    gh api "$issues/$number/comments" -f body="The [daily visit]($run) works again." --silent
    gh api -X PATCH "$issues/$number" -f state=closed --silent
  fi
done
