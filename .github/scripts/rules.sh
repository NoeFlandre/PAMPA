#!/usr/bin/env bash
# rules.sh: the project's own lint rules (.github/rules/README.md). Each rule has a test with the code that once
# broke, each test passes, and no code breaks a rule. An exception that is no longer needed fails too.
set -euo pipefail
cd "$(dirname "$0")/../.."
tool() { uv run --project packages/common "$@"; }

rules="$(find .github/rules/python .github/rules/shell -name '*.yml' -exec basename {} .yml \; | sort)"
tests="$(find .github/rules/tests -name '*-test.yml' -exec basename {} -test.yml \; | sort)"
diff <(echo "$rules") <(echo "$tests") || { echo "Each rule needs one test, and each test one rule."; exit 1; }
tool ast-grep test --skip-snapshot-tests
tool ast-grep scan --no-ignore hidden --error .

# The rules of Ruff and ty that we count on are on in every package.
cd packages/common
kept=../../.github/rules
uv run ruff check "$kept"
uv run ruff format --check "$kept"
uv run pytest -q -p no:cacheprovider --no-cov "$kept"
