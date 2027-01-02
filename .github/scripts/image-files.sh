#!/usr/bin/env bash
# image-files.sh BASE: print the files that it reads, one per line, without each packages/<name>/pyproject.toml whose
# only changes from BASE to HEAD are comments or settings of the checks. The images install nothing from those, so
# a pull request does not build them again for a new lint exception. A file that is new, gone or not valid stays.
set -euo pipefail
python3 -c '
import subprocess, sys, tomllib

# A table that is not listed here counts, such as [tool.uv], which the images are installed and built with.
CHECKS = {"columns", "coverage", "deptry", "importlinter", "mutmut", "pylint", "pytest", "ruff", "ty", "typos", "vulture"}

def installed(revision, file):
    """What an image can read in a pyproject.toml, or None if it is not there or not valid."""
    shown = subprocess.run(["git", "show", f"{revision}:{file}"], capture_output=True, text=True)
    try:
        settings = tomllib.loads(shown.stdout) if shown.returncode == 0 else None
    except tomllib.TOMLDecodeError:
        return None
    if settings and "tool" in settings:
        settings["tool"] = {name: table for name, table in settings["tool"].items() if name not in CHECKS}
    return settings

for file in sys.stdin.read().splitlines():
    if file.startswith("packages/") and file.endswith("/pyproject.toml"):
        before = installed(sys.argv[1], file)
        if before is not None and before == installed("HEAD", file):
            print(f"{file}: only settings of the checks changed", file=sys.stderr)
            continue
    print(file)
' "$1"
