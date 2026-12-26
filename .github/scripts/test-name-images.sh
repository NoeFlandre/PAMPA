#!/usr/bin/env bash
# Tests of name-images.sh, on a small repository and with a docker and a uvx that only write down their calls:
# run `bash .github/scripts/test-name-images.sh` (make workflows does).
set -euo pipefail
script="$(cd "$(dirname "$0")" && pwd)/name-images.sh"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
failures=0

mkdir "$work/bin" "$work/repo"
cat > "$work/bin/docker" << 'EOF'
#!/usr/bin/env bash
case "$*" in
  "buildx imagetools inspect "*) grep -qxF "${!#}" "$BUILT" ;;
  "buildx imagetools create "*) echo "$5 <- $6" >> "$NAMED" ;;
  login*) cat > /dev/null ;;
esac
EOF
printf '#!/usr/bin/env bash\necho token\n' > "$work/bin/uvx"
chmod +x "$work/bin/"*
export PATH="$work/bin:$PATH" BUILT="$work/built" NAMED="$work/named" GITHUB_STEP_SUMMARY="$work/summary"
export GIT_AUTHOR_NAME=t GIT_AUTHOR_EMAIL=t GIT_COMMITTER_NAME=t GIT_COMMITTER_EMAIL=t

cd "$work/repo"
git init -q
commit() {  # commit FILE TEXT: print the new commit
  mkdir -p "$(dirname "$1")"
  echo "$2" >> "$1"
  git add . && git -c commit.gpgsign=false commit -qm "$1" && git rev-parse HEAD
}
# expect NAME STATUS TAG LINE...: the script ends with STATUS and names exactly these images
expect() {
  local name="$1" status="$2" tag="$3" got=0; shift 3
  : > "$NAMED"
  bash "$script" "$tag" > "$work/out" 2>&1 || got=$?
  if [ "$got" != "$status" ] || [ "$(cat "$NAMED")" != "$(printf '%s\n' "$@" | sed '/^$/d')" ]; then
    echo "FAIL name-images.sh, $name: status $got"; cat "$work/out" "$NAMED"; failures=$((failures + 1))
  fi
}

r=cr.hf.co/noeflandre
commit .github/workflows/image.yml 'flavours: jobs label' > /dev/null
commit packages/assessment/a 1 > /dev/null
commit packages/photos/a 1 > /dev/null
a="$(commit packages/corpus/a 1)"
printf '%s\n' "$r/pampa-corpus:$a" "$r/pampa-corpus:label-$a" > "$BUILT"
expect "a flavour the commit does not build is passed over" 0 corpus-v1 \
  "$r/pampa-corpus:corpus-v1 <- $r/pampa-corpus:$a" "$r/pampa-corpus:label-corpus-v1 <- $r/pampa-corpus:label-$a"

c="$(commit packages/common/a 1)"
commit .github/images.json 'vllm' > /dev/null
expect "a flavour the commit builds must have its image" 1 corpus-v2 \
  "$r/pampa-corpus:corpus-v2 <- $r/pampa-corpus:$a" "$r/pampa-corpus:label-corpus-v2 <- $r/pampa-corpus:label-$a"
grep -q "::warning::.*$a" "$work/out" || { echo "FAIL name-images.sh: an older image without a warning"; failures=$((failures + 1)); }

printf '%s\n' "$r/pampa-"{corpus:,corpus:label-,corpus:vllm-,assessment:,photos:}"$c" > "$BUILT"
expect "a release of the whole repository names every image" 0 v3.1.0 \
  "$r/pampa-corpus:v3.1.0 <- $r/pampa-corpus:$c" "$r/pampa-corpus:label-v3.1.0 <- $r/pampa-corpus:label-$c" \
  "$r/pampa-corpus:vllm-v3.1.0 <- $r/pampa-corpus:vllm-$c" "$r/pampa-assessment:v3.1.0 <- $r/pampa-assessment:$c" \
  "$r/pampa-photos:v3.1.0 <- $r/pampa-photos:$c"
expect "a release of one package names its images only" 0 photos-v4.1 "$r/pampa-photos:photos-v4.1 <- $r/pampa-photos:$c"
expect "common has no image" 0 common-v1.0.0 ""

[ "$failures" -eq 0 ] && echo "name-images.sh: all tests pass"
exit "$failures"
