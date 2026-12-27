"""The rules of Ruff and ty that past bugs asked for stay on, in every package.

An ignore added to a settings file, or a rule that a new version renames, would switch one off without a word.
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

PACKAGES = Path(__file__).parents[2] / "packages"

# One line of code for each kind of bug, and the rule that refuses it.
RUFF = {
    # f1cdaf25: areas of 0.0
    "BLE001": "def f():\n    try:\n        g()\n    except Exception:\n        return 0",
    "S110": "try:\n    g()\nexcept Exception:\n    pass",  # a failure nobody saw
    "PLW1510": "subprocess.run(['ssh'], timeout=1)",  # 08de17bc: a failed pull, and the job went on
    "PLW1514": "Path('a').write_text('é')",  # c63b2578: another encoding on another machine
    "SIM115": "file = open('a', encoding='utf-8')",  # c68bcd4d: files left open
    "B905": "zip([1], [2, 3])",  # rows paired with the wrong ones
    "B023": "calls = [lambda: item for item in range(3)]",  # every call saw the last item
    "B909": "rows = [1]\nfor row in rows:\n    rows.remove(row)",
    "DTZ005": "datetime.datetime.now()",  # the hour of the machine
    "F821": "missing_name()",
    "S113": "requests.get('https://example.org')",
    "S307": "eval('1')",
}
TY = {
    "missing-attribute": "Path('a').read_txt()",
    "invalid-argument-type": "def f(count: int) -> int: ...\nf('3')",
    "unknown-argument": "def g(*, revision: str) -> None: ...\ng(release='v5')",
    "missing-argument": "def h(revision: str) -> None: ...\nh()",
    "invalid-explicit-return": "def k() -> int:\n    return None",
}
IMPORTS = "import datetime\nimport subprocess\nfrom pathlib import Path\nimport requests\n"


def _run(command: list[str], package: str, **options) -> str:
    done = subprocess.run(
        command, cwd=PACKAGES / package, capture_output=True, text=True, check=False, timeout=60, **options
    )
    return done.stdout


@pytest.mark.parametrize("package", ["assessment", "common", "corpus", "photos"])
def test_ruff_still_refuses_what_once_broke(package):
    code = IMPORTS + "\n".join(RUFF.values())
    name = f"src/pampa_{package}/new_module.py"
    found = _run(
        ["ruff", "check", "--output-format=json", f"--stdin-filename={name}", "-"], package, input=code
    )
    assert RUFF.keys() - {problem["code"] for problem in json.loads(found)} == set()


@pytest.mark.parametrize("package", ["assessment", "common", "corpus", "photos"])
def test_ty_still_refuses_what_once_broke(package, tmp_path):
    file = tmp_path / "new_module.py"
    file.write_text("from pathlib import Path\n" + "\n".join(TY.values()), encoding="utf-8")
    settings = ["--project=.", "--python", str(PACKAGES / "common" / ".venv")]
    found = _run(["ty", "check", *settings, "--output-format=concise", str(file)], package)
    assert TY.keys() - set(re.findall(r"error\[([\w-]+)\]", found)) == set()
