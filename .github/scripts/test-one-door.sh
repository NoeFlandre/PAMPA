#!/usr/bin/env bash
# Tests of one-door.sh, on a repository made for each: `make workflows` runs them.
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/one-door.sh"
failures=0
# expect WANT PATH CONTENT [EXCEPTION]: one-door.sh passes or fails (WANT) on a repository with this one file.
expect() {
  local want="$1" path="$2" content="$3" exception="${4:-}" repo got=pass
  repo="$(mktemp -d)"
  mkdir -p "$repo/.github/scripts" "$(dirname "$repo/$path")"
  printf '# a comment\n\n%s\n' "$exception" > "$repo/.github/scripts/one-door.txt"
  printf '%s\n' "$content" > "$repo/$path"
  git -C "$repo" init -q
  git -C "$repo" add .
  bash "$script" "$repo" > /dev/null || got=fail
  rm -rf "$repo"
  if [ "$got" != "$want" ]; then echo "FAIL one-door.sh: $path with '$content' gives $got, want $want"; failures=1; fi
}
expect pass src/a.py 'from pampa_common.hub import Hub'
expect fail src/a.py 'from huggingface_hub import HfApi'
expect fail src/a.py '    import huggingface_hub as h'
expect fail src/a.py 'pl.scan_parquet("hf://datasets/me/data/*.parquet")'
expect fail src/a.py 'root = f"hf://datasets/{repo}"'
expect fail job.sh 'uvx --from huggingface_hub hf upload me/data .'
expect fail .github/workflows/a.yml '  run: hf download me/data'
expect fail Makefile '	hf repo create me/data'
expect fail image/Dockerfile 'RUN hf download me/model'
expect pass docs/page.md 'from huggingface_hub import snapshot_download'
expect pass packages/a/tests/test_a.py 'from huggingface_hub import constants'
expect pass src/a.py '# Errors of huggingface_hub that are an OSError'
expect pass src/a.py 'import huggingface_hub' 'src/a.py  the reason'
expect pass space/app/a.py 'import huggingface_hub' 'space  the reason'
expect fail src/a.py 'import huggingface_hub' 'src/b.py  the reason'
expect fail src/a.py 'import os' 'src/a.py  a reason that is gone'
expect fail src/a.py 'api.merge_pull_request(repo, 3)'
expect fail src/a.py 'import huggingface_hub; huggingface_hub.HfApi().delete_repo("me/data")' 'src/a.py  the reason'
expect fail src/a.py 'api.create_tag(repo, tag="v1")'
expect pass packages/a/tests/test_a.py 'api.create_tag(repo, tag="v1")'
[ "$failures" -eq 0 ] && echo "one-door.sh: all tests pass"
exit "$failures"
