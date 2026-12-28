#!/usr/bin/env bash
# library-range.sh oldest|newest [EXTRA...]: test the package of the current folder with the oldest or the newest
# versions of the libraries that its pyproject.toml accepts, where the lock file and `make check` hold one version of
# each. `oldest` also takes the oldest Python it accepts, `newest` takes UV_PYTHON, or else 3.14.
# Name the extras whose code the tests run: the ones for GPU jobs are for engines/.
#   cd packages/corpus && bash ../../.github/scripts/library-range.sh oldest explorer
set -euo pipefail
END="${1:?usage: library-range.sh oldest|newest [EXTRA...]}"
shift
case "$END" in
  oldest)
    resolution=lowest-direct  # the libraries it names, not the ones that come with them
    python="$(sed -nE 's/^requires-python = ">=([0-9.]+).*/\1/p' pyproject.toml)"
    # An old library may use what a newer one has since deprecated. That is a failure only at the newest end.
    pytest=(-W default::DeprecationWarning -W default::PendingDeprecationWarning)
    ;;
  newest) resolution=highest python="${UV_PYTHON:-3.14}" pytest=() ;;
  *) echo "library-range.sh: oldest or newest, not $END" >&2; exit 1 ;;
esac
unset UV_PYTHON
venv="$PWD/.venv-$END"
asked="$venv/asked.txt" wanted="$venv/wanted.txt"
extras="$(IFS=,; echo "$*")"

uv venv --quiet --clear --python "$python" "$venv"
echo "--editable .[$extras]" > "$asked"
uv pip compile --quiet --upgrade --no-header --no-annotate --python-version "$python" --resolution "$resolution" \
  --group dev "$asked" --output-file "$wanted"
echo "The $END versions, on Python $python:"
cat "$wanted"
# From wheels only: a version that has none for this Python asks every user for a compiler. actionlint never has one.
grep '^actionlint-py==' "$wanted" > "$asked" || true
uv pip install --quiet --python "$venv" --requirement "$asked"
uv pip install --quiet --python "$venv" --no-build --requirement "$wanted"
make --no-print-directory test-all PYTHON="$venv/bin/python" OPTIONS="${pytest[*]}"
