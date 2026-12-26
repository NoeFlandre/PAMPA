import re
from pathlib import Path

ROOT = Path(__file__).parents[1]
# A script or source file that a command, a script or a constant names from a site's home, as in
# "bash pampa/scripts/g5k/dispatch.sh start" or PYTHONPATH=pampa/src.
FROM_HOME = re.compile(r"(?:bash |python3 |PYTHONPATH=|\")([A-Za-z_]+)/((?:scripts/g5k|src)(?:/[\w./-]*)?)")
FILES = [
    ROOT / "docs/grid5000.md",
    *(ROOT / "scripts/g5k").glob("*.sh"),
    *(ROOT / "src/pampa_photos/g5k").glob("*.py"),
]


def test_every_path_from_a_sites_home_goes_through_the_link_the_docs_create():
    assert "ln -sfn pampa-repo/packages/photos pampa;" in (ROOT / "docs/grid5000.md").read_text(
        encoding="utf-8"
    )
    named = {found for file in FILES for found in FROM_HOME.findall(file.read_text(encoding="utf-8"))}
    assert {folder for folder, _ in named} == {"pampa"}
    assert [path for _, path in sorted(named) if not (ROOT / path).exists()] == []
