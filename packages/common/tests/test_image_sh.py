"""`image.sh`, the job scripts' image helper: the Hub token comes from the environment, not a fixed path,
and the image is named by the last commit that touched the job's code."""

import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="a job script: the nodes run Linux")
IMAGE_SH = Path(__file__).parents[1] / "shared" / "image.sh"


def run(function: str, *args: str, **env: str) -> subprocess.CompletedProcess[str]:
    """Run one of image.sh's functions alone: sourcing the whole file would pull an image."""
    script = f'source <(sed -n "/^{function}() {{/,/^}}/p" {IMAGE_SH}); {function} "$@"'
    return subprocess.run(
        ["bash", "-c", script, "bash", *args], env=env, capture_output=True, text=True, check=False
    )


def hub_token(home: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return run("hub_token", HOME=str(home), **env)


@pytest.fixture
def home(tmp_path: Path) -> Path:
    (tmp_path / ".hf_token").write_text("hf_home_file\n")
    return tmp_path


def test_hub_token_prefers_hf_token(home: Path) -> None:
    assert hub_token(home, HF_TOKEN="hf_env").stdout == "hf_env\n"


def test_hub_token_reads_the_file_named_by_hf_token_path(home: Path) -> None:
    other = home / "elsewhere"
    other.write_text("hf_other\n")

    assert hub_token(home, HF_TOKEN_PATH=str(other)).stdout == "hf_other\n"


def test_hub_token_defaults_to_the_home_file(home: Path) -> None:
    assert hub_token(home).stdout == "hf_home_file\n"


def test_hub_token_falls_back_to_the_hub_cache(tmp_path: Path) -> None:
    cache = tmp_path / ".cache" / "huggingface"
    cache.mkdir(parents=True)
    (cache / "token").write_text("hf_cache\n")

    assert hub_token(tmp_path).stdout == "hf_cache\n"


def test_hub_token_fails_when_there_is_none(tmp_path: Path) -> None:
    missing = hub_token(tmp_path)
    assert (missing.returncode != 0, missing.stdout) == (True, "")
    assert "no Hub token" in missing.stderr


def git(repo: Path, *args: str) -> str:
    command = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


def commit(repo: Path, path: str) -> str:
    (repo / path).parent.mkdir(parents=True, exist_ok=True)
    (repo / path).write_text(f"{(repo / path).read_text() if (repo / path).exists() else ''}x")
    git(repo, "add", path)
    git(repo, "commit", "-qm", path)
    return git(repo, "rev-parse", "HEAD")


@pytest.fixture
def monorepo(tmp_path: Path) -> dict[str, str]:
    """A checkout whose commits touch, in order: the package, common, then another package."""
    git(tmp_path, "init", "-q")
    return {
        "root": str(tmp_path),
        "package": commit(tmp_path, "packages/corpus/a"),
        "common": commit(tmp_path, "packages/common/b"),
        "other": commit(tmp_path, "packages/photos/c"),
    }


def test_image_commit_is_the_head_without_paths(monorepo: dict[str, str]) -> None:
    assert run("image_commit", monorepo["root"]).stdout == f"{monorepo['other']}\n"


def test_image_commit_is_the_last_commit_that_touched_the_paths(monorepo: dict[str, str]) -> None:
    assert run("image_commit", monorepo["root"], "packages/corpus").stdout == f"{monorepo['package']}\n"
    both = run("image_commit", monorepo["root"], "packages/corpus", "packages/common")
    assert both.stdout == f"{monorepo['common']}\n"


FAKE_APPTAINER = """#!/usr/bin/env bash
# Records each call with its cache folder; `pull` writes the SIF and notes whether a layer was cached.
echo "$APPTAINER_CACHEDIR $*" >> "$CALLS"
if [ "$1 $2" = "--quiet pull" ]; then
  if [ -e "$APPTAINER_CACHEDIR/layer" ]; then echo cached >> "$CALLS"; fi
  mkdir -p "$APPTAINER_CACHEDIR" && touch "$APPTAINER_CACHEDIR/layer"
  [ -z "$FAIL" ] && echo sif > "$3"
  [ -z "$FAIL" ]
fi
"""


def pull(tmp_path: Path, digest: str, **env: str) -> subprocess.CompletedProcess[str]:
    """``image_pull`` alone, with a fake ``apptainer`` that records its calls in ``calls``."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (bin_dir / "apptainer").write_text(FAKE_APPTAINER)
    (bin_dir / "apptainer").chmod(0o755)
    functions = " ".join(
        f'<(sed -n "/^{name}() {{/,/^}}/p" {IMAGE_SH})' for name in ("hub_token", "image_pull")
    )
    script = f'for f in {functions}; do source $f; done; image_pull "$@"'
    image = f"cr.hf.co/o/r@sha256:{digest}"
    path = f"{bin_dir}:/usr/bin:/bin"
    return subprocess.run(
        ["bash", "-c", script, "bash", image],
        env={
            "PATH": path,
            "HF_TOKEN": "hf",
            "IMAGE_CACHE": str(tmp_path / "images"),
            "CALLS": str(tmp_path / "calls"),
            **env,
        },
        capture_output=True,
        text=True,
        check=False,
    )


def test_a_pull_reuses_the_layers_an_earlier_pull_on_the_node_downloaded(tmp_path: Path) -> None:
    assert pull(tmp_path, "aaa").returncode == 0
    assert pull(tmp_path, "bbb").returncode == 0

    calls = (tmp_path / "calls").read_text().splitlines()
    pulls = [line for line in calls if " pull " in line]
    assert len(pulls) == 2
    assert all(line.startswith(f"{tmp_path / 'images' / 'cache'} ") for line in pulls)
    assert calls.count("cached") == 1


def test_layers_no_pull_used_for_a_day_are_cleaned_from_the_shared_cache(tmp_path: Path) -> None:
    pull(tmp_path, "aaa")

    calls = (tmp_path / "calls").read_text().splitlines()
    assert f"{tmp_path / 'images' / 'cache'} cache clean --force --days 1" in calls


def test_an_image_already_pulled_is_not_pulled_again(tmp_path: Path) -> None:
    first, second = pull(tmp_path, "aaa"), pull(tmp_path, "aaa")

    assert first.stdout == second.stdout == f"{tmp_path / 'images' / 'aaa.sif'}\n"
    assert sum(" pull " in line for line in (tmp_path / "calls").read_text().splitlines()) == 1


def test_a_failed_pull_leaves_no_image_and_fails(tmp_path: Path) -> None:
    result = pull(tmp_path, "aaa", FAIL="1")

    assert result.returncode == 1
    assert "could not pull" in result.stderr
    assert not list((tmp_path / "images").glob("aaa.sif*"))
