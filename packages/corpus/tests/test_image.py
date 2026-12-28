"""The runtime images (Dockerfile, the root image.yml): a commit that changes no dependency reuses the
dependency layer.

The layer holding the virtual environment is 4.4 GB (jobs) and 10 GB with CUDA (label): rebuilding it costs CI
minutes, and every Grid'5000 node pulls it again.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).parents[1]


def stages(dockerfile: str) -> dict[str, str]:
    """Each named stage of a Dockerfile: its name and its text."""
    parts = re.split(r"^FROM \S+(?: AS (\S+))?$", dockerfile, flags=re.MULTILINE)
    return {name: body for name, body in zip(parts[1::2], parts[2::2], strict=True) if name}


def test_the_dependencies_install_from_the_exported_lock_not_from_pyproject() -> None:
    dockerfile = stages((ROOT / "Dockerfile").read_text())

    assert "uv export --frozen" in dockerfile["lock"]
    assert "COPY --from=lock /pylock.toml" in dockerfile["deps"]
    assert "-r /pylock.toml" in dockerfile["deps"]
    assert "pyproject.toml" not in dockerfile["deps"]
    assert "uv.lock" not in dockerfile["deps"]


def test_ci_caches_every_stage_of_the_image() -> None:
    monorepo = next(path for path in ROOT.parents if (path / ".github").is_dir())  # also from mutants/
    workflow = (monorepo / ".github" / "workflows" / "image.yml").read_text()

    cache_to = workflow.split("cache-to:")[1].split("- name:")[0]

    assert "mode=max" in cache_to


def test_every_starting_image_is_locked_by_its_digest() -> None:
    """A tag moves: two builds of the same code could start from different systems."""
    starts = re.findall(r"^FROM (\S+[:/]\S+)", (ROOT / "Dockerfile").read_text(), flags=re.MULTILINE)

    assert starts
    assert all(re.search(r":[^@]+@sha256:[0-9a-f]{64}$", start) for start in starts)


def test_the_image_is_tested_with_every_library_that_only_its_jobs_import() -> None:
    """ty lists them: the modules that the code imports inside a job, from an extra."""
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text())
    checked = re.findall(r"[\w.]+", stages((ROOT / "Dockerfile").read_text())["test"])

    libraries = pyproject["tool"]["ty"]["analysis"]["allowed-unresolved-imports"]

    no_job = {"wtpsplit"}  # the `grow` extra splits texts on any computer
    assert {name.split(".")[0] for name in checked} >= set(libraries) - no_job
