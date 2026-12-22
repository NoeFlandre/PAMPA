"""The caption environments: `uv sync --frozen` accepts their locks, and they hold what the workers import."""

import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from pampa_photos.g5k.models import PROFILES

PACKAGE = Path(__file__).parents[1]
PROJECTS = sorted({profile.project for profile in PROFILES.values()})
# Prints the libraries that the worker's command line and its two steps import.
IMPORTED = """
import sys
from importlib.metadata import packages_distributions
import pampa_photos.caption, pampa_photos.caption_embed, pampa_photos.cli
owners = packages_distributions()
print(*{name for module in list(sys.modules) for name in owners.get(module.split(".")[0], [])}, sep="\\n")
"""


def locked(project: str) -> dict[str, dict[str, str]]:
    lock = tomllib.loads((PACKAGE / project / "uv.lock").read_text())
    return {package["name"]: package["source"] for package in lock["package"]}


@pytest.mark.parametrize("project", PROJECTS)
def test_the_lock_holds_the_project_and_the_pinned_common(project):
    config = tomllib.loads((PACKAGE / project / "pyproject.toml").read_text())
    sources = locked(project)
    assert sources[config["project"]["name"]] == {"virtual": "."}
    pin = config["tool"]["uv"]["sources"]["pampa-common"]
    assert sources["pampa-common"]["git"].startswith(f"{pin['git']}?")
    assert sources["pampa-common"]["git"].endswith(f"#{pin['rev']}")


@pytest.mark.parametrize("project", PROJECTS)
def test_the_lock_holds_every_library_the_workers_import(project):
    result = subprocess.run([sys.executable, "-c", IMPORTED], capture_output=True, text=True, check=True)
    imported = {re.sub(r"[-_.]+", "-", name).lower() for name in result.stdout.split()}
    assert "polars" in imported
    assert imported - {"pampa-photos"} <= locked(project).keys()
