#!/usr/bin/env bash
# one-door.sh [DIR]: fail if code of the repository DIR (default: this one) goes around `pampa_common.hub`, the
# one module that talks to the Hugging Face Hub (packages/common/docs/adr/0001-one-door-to-the-hub.md).
# It looks for an import of huggingface_hub, the `hf` command and a table read from an `hf://` path, in every
# Python file, shell script, workflow, Makefile and Dockerfile. Tests may use what they like: they run offline.
# Nothing may merge a pull request, tag, or delete a repository or its history, the module included: only the
# owner of a dataset does that.
# DIR/.github/scripts/one-door.txt lists the exceptions. One that is no longer needed fails too.
set -euo pipefail
cd "${1:-$(dirname "$0")/../..}"
export LC_ALL=C

around='(import|from) +huggingface_hub'
around+='|\b(hf|huggingface-cli) +(api|auth|buckets?|cache|download|jobs|repos?|upload(-large-folder)?)\b'
around+='|(scan|read)_[a-z]+\( *f?["'\'']hf://|= *f?["'\'']hf://'
owners='\.(merge_pull_request|(create|delete)_(tag|branch)|delete_repo|move_repo|super_squash_history|update_repo_settings|permanently_delete_lfs_files)\('
code=('*.py' '*.sh' '*.yml' '*.yaml' '*Makefile' '*.mk' '*Dockerfile*')
failures=0

exceptions=()
while read -r path _; do
  case "$path" in '' | '#'*) continue ;; esac
  exceptions+=("$path")
  git grep -qE "$around" -- ":(literal)$path" ||
    { echo "$path: one-door.txt lists it, and it no longer goes around pampa_common.hub"; failures=1; }
done < .github/scripts/one-door.txt

skip=(':!:**/tests/**' ':!:.github/scripts/*one-door*')
if git grep -nE "$around" -- "${code[@]}" "${skip[@]}" "${exceptions[@]/#/:(exclude,literal)}"; then
  echo "These lines go around pampa_common.hub: use its Hub, or list the file in one-door.txt with the reason."
  failures=1
fi
if git grep -nE "$owners" -- "${code[@]}" "${skip[@]}"; then
  echo "These lines do what only the owner of a dataset does: merge, tag or delete."
  failures=1
fi
[ "$failures" -eq 0 ] && echo "one door: all Hub access goes through pampa_common.hub"
exit "$failures"
