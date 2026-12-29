"""`check_image.py`, which CI runs in each job image before it publishes the image."""

import subprocess
import sys
from pathlib import Path

import pytest

CHECK_IMAGE = Path(__file__).parents[1] / "shared" / "check_image.py"


@pytest.fixture
def package(tmp_path: Path) -> Path:
    """A package of two modules, one of them in a subpackage, and a __main__ that must not run."""
    root = tmp_path / "shop"
    (root / "sub").mkdir(parents=True)
    (root / "__init__.py").touch()
    (root / "__main__.py").write_text("raise SystemExit(9)")
    (root / "sub" / "__init__.py").touch()
    (root / "sub" / "part.py").write_text("PRICE = 1")
    return root


def check(package: Path, *targets: str) -> subprocess.CompletedProcess[str]:
    command = [sys.executable, str(CHECK_IMAGE), "shop", *targets]
    env = {"PYTHONPATH": str(package.parent), "PATH": "/usr/bin:/bin"}
    return subprocess.run(command, env=env, capture_output=True, text=True, check=False)  # noqa: S603


def test_an_image_that_loads_everything_passes(package: Path) -> None:
    result = check(package, "json", "json:loads", "shop.sub.part:PRICE")

    assert result.returncode == 0
    assert result.stdout == "shop: 6 checks, 0 failures\n"


def test_a_module_of_the_package_that_does_not_import_fails(package: Path) -> None:
    (package / "sub" / "part.py").write_text("import no_such_library")

    result = check(package)

    assert result.returncode == 1
    assert "FAIL shop.sub.part: ModuleNotFoundError" in result.stdout


def test_a_module_whose_name_starts_with_so_is_not_a_shared_library(package: Path) -> None:
    (package / "sub" / "sources.py").touch()

    result = check(package)

    assert result.returncode == 0
    assert result.stdout == "shop: 4 checks, 0 failures\n"


def test_every_failure_is_reported(package: Path) -> None:
    result = check(package, "no_such_library", "json:no_such_name", "libnosuch.so.1", "no_such_header.h")

    assert result.returncode == 1
    failed = [line.split(":")[0] for line in result.stdout.splitlines() if line.startswith("FAIL")]
    assert failed == ["FAIL no_such_library", "FAIL json", "FAIL libnosuch.so.1", "FAIL no_such_header.h"]


def test_a_subpackage_that_does_not_import_is_reported_once(package: Path) -> None:
    (package / "sub" / "__init__.py").write_text("import no_such_library")

    result = check(package)

    assert result.returncode == 1
    assert result.stdout.count("FAIL shop.sub:") == 1
