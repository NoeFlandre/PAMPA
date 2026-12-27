#!/usr/bin/env bash
# test-mutation-gate.sh: `make mutate` on a tiny package whose result is known. Twelve past bugs were in the check
# itself: a new version of mutmut worded a result another way, and the check counted nothing and passed.
# Of the 15 changes mutmut makes here, the tests catch 8 and miss 5, and 2 never end.
set -euo pipefail
packages="$(cd "$(dirname "$0")/../../packages" && pwd)"
tiny="$(mktemp -d)"
trap 'rm -rf "$tiny"' EXIT
mkdir -p "$tiny/src/tiny" "$tiny/tests"
cat > "$tiny/src/tiny/__init__.py" <<'PY'
def double(value: int) -> int:
    return value * 2


def label(value: int) -> str:
    return "many" if value > 1 else "one"


def countdown(value: int) -> int:
    while value > 0:
        value -= 1
    return value
PY
cat > "$tiny/tests/test_tiny.py" <<'PY'
from tiny import countdown, double, label


def test_tiny():
    assert double(3) == 6
    assert label(5) == "many"
    assert countdown(3) == 0
PY
cat > "$tiny/pyproject.toml" <<'TOML'
[project]
name = "tiny"
version = "0"

[tool.mutmut]
source_paths = ["src/tiny/"]
pytest_add_cli_args_test_selection = ["tests/"]
TOML
printf 'MUTATION_FLOOR := 0.7\ninclude %s/package.mk\n' "$packages" > "$tiny/Makefile"

if out="$(PYTHONPATH=src UV_PROJECT="$packages/common" make -C "$tiny" mutate 2>&1)"; then
  echo "$out"
  echo "FAIL a score of 66.7% passed a floor of 70%"
  exit 1
fi
wanted="mutation score 66.7% (2 caught only because the tests hung or crashed) is below the floor of 70.0%"
if ! grep -qF "$wanted" <<< "$out"; then
  echo "$out"
  echo "FAIL the check did not say: $wanted"
  exit 1
fi
echo "test-mutation-gate.sh: the check counts what it should"
