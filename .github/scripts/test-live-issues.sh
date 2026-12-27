#!/usr/bin/env bash
# Tests of live-issues.sh, with a stand-in for gh: `make workflows` runs them.
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/live-issues.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0
# The stand-in lists the issues of $OPEN, and writes each change that it is asked for as one line.
cat > "$work/gh" <<'GH'
#!/usr/bin/env bash
case "$*" in
  *state=open*) echo "$OPEN" ;;
  *) echo "$*" | tr '\n' ' ' >> "$CALLS"; echo >> "$CALLS" ;;
esac
GH
chmod +x "$work/gh"
export PATH="$work:$PATH" CALLS="$work/calls" OPEN
export GITHUB_REPOSITORY=me/repo GITHUB_SERVER_URL=https://github.test GITHUB_RUN_ID=7

# expect REPORT OPEN [CALL...]: with this report of the page "Map" and these open issues, live-issues.sh makes
# exactly these calls. Each CALL is a pattern.
expect() {
  local report="$1" calls=() call i=0; OPEN="$2"; shift 2
  rm -rf "$work/reports" "$CALLS"; mkdir "$work/reports"; touch "$CALLS"
  printf '%s' "$report" > "$work/reports/Map.md"
  bash "$script" "$work/reports"
  mapfile -t calls < "$CALLS"
  if [ "${#calls[@]}" -ne "$#" ]; then
    echo "FAIL live-issues.sh: '$report' with $OPEN makes ${#calls[@]} calls, want $#"; failures=1; return
  fi
  for call in "$@"; do
    # shellcheck disable=SC2053  # a pattern
    [[ "${calls[i]}" == $call ]] ||
      { echo "FAIL live-issues.sh: '$report' with $OPEN calls ${calls[i]}, want $call"; failures=1; }
    i=$((i + 1))
  done
}
mine='[{"number": 3, "title": "Other: the live page does not work"}, {"number": 5, "title": "Map: the live page does not work"}]'
expect '' '[]'
expect 'Broken.' '[]' 'api repos/me/repo/issues -f title=Map: the live page does not work -f body=Broken.*actions/runs/7*bug*'
expect 'Broken.' "$mine" 'api -X PATCH repos/me/repo/issues/5 -f body=Broken.*'
expect '' "$mine" 'api repos/me/repo/issues/5/comments *works again*' 'api -X PATCH repos/me/repo/issues/5 -f state=closed*'
[ "$failures" -eq 0 ] && echo "live-issues.sh: all tests pass"
exit "$failures"
