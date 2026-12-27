"""The command line starts fast: it loads its data and drawing libraries only once a command needs them.

Each package links to this file. It lists what the command line loads instead of timing it, so a slow computer
cannot fail it. When it fails, move the import that brings the library into the function that uses it.
"""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

PACKAGE = Path(__file__).parents[1]
LIST = """
import importlib, json, sys
import typer
before = set(sys.modules)
importlib.import_module(sys.argv[1])
loaded = {name.split(".")[0] for name in set(sys.modules) - before} - sys.stdlib_module_names
print(json.dumps(sorted(loaded)))
"""


def test_the_command_line_loads_only_typer_and_our_own_code() -> None:
    scripts = tomllib.loads((PACKAGE / "pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]
    module = next(iter(scripts.values())).split(":")[0]

    listed = subprocess.run(
        [sys.executable, "-c", LIST, module], capture_output=True, text=True, check=True, timeout=60
    )

    assert set(json.loads(listed.stdout)) - {"pampa_common", module.split(".")[0]} == set()
