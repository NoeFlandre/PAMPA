"""`caption_worker.sh`: the job runs the captioner from the image the dispatcher names, and cleans up.

Its site has a copy of the code without the git history."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from pampa_photos.g5k.models import PROFILES

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="a job script: the nodes run Linux")
PACKAGE = Path(__file__).parents[1]
COMMIT = "c" * 40
FREE_KB = {"large": 100_000_000, "small": 20_000_000}
FAKES = {
    "nvidia-smi": 'case "$*" in *nounits*) echo 46068 ;; *) echo "L40S, 46068 MiB" ;; esac',
    "df": 'echo Avail; echo "$FREE_KB"',
    # The registry: a token, then the digest of the one image that CI built.
    "curl": """case "$*" in
  *"/manifests/$IMAGE_TAG_BUILT") echo "docker-content-digest: sha256:abc" ;;
  *token*) echo '{"token":"t"}' ;;
  *) exit 22 ;;
esac""",
    # Writes down what runs in the image, and with which code commit and image cache.
    "apptainer": """case "$1 $2" in
  "--quiet pull") echo sif > "$3"; echo "pull $3" >> "$CALLS" ;;
  exec*) shift; while [ "${1#--}" != "$1" ]; do [ "$1" = --nv ] || shift; shift; done
         echo "$1 | ${*:2} | $CODE_COMMIT" >> "$CALLS" ;;
esac""",
}


@pytest.fixture
def site(tmp_path: Path) -> Path:
    """A site's home: the code as rsync leaves it (links followed, no .git), a GPU node's commands."""
    for folder in ("scripts", "src"):
        shutil.copytree(PACKAGE / folder, tmp_path / "pampa" / folder)
    (tmp_path / "bin").mkdir()
    for name, body in FAKES.items():
        (tmp_path / "bin" / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (tmp_path / "bin" / name).chmod(0o755)
    return tmp_path


def run(site: Path, name: str, *, built: str, free: str = "large") -> tuple[int, list[str]]:
    env = {
        "PATH": f"{site / 'bin'}:{os.environ['PATH']}",
        "HOME": str(site),
        "HF_TOKEN": "hf",
        "OAR_JOB_ID": f"test-{site.name}",
        "CALLS": str(site / "calls"),
        "IMAGE_TAG_BUILT": built,
        "FREE_KB": str(FREE_KB[free]),
        "IMAGE_CACHE": str(site / "images"),
    }
    worker = [
        shutil.which("bash") or "bash",
        str(site / "pampa/scripts/g5k/caption_worker.sh"),
        "220",
        COMMIT,
    ]
    result = subprocess.run([*worker, name], env=env, capture_output=True, text=True, check=False)  # noqa: S603  our script
    calls = site / "calls"
    return result.returncode, calls.read_text().splitlines() if calls.exists() else []


@pytest.mark.parametrize("name", PROFILES)
def test_a_worker_downloads_its_model_and_runs_its_command_in_its_image(site: Path, name: str) -> None:
    profile = PROFILES[name]
    status, calls = run(site, name, built=f"{profile.image}-{COMMIT}")
    assert status == 0

    pull, cuda, download, command = calls
    assert pull == f"pull {site / 'images' / 'abc.sif'}.partial"
    assert "torch.cuda.is_available()" in cuda
    repo, revision = profile.source.split("@")
    model = f"/dev/shm/pampa-model-test-{site.name}"
    assert f"hf download {repo} --revision {revision} --local-dir {model} | {COMMIT}" in download
    guard = f"python -m pampa_common.dispatch.guard {site / 'pampa-work'} test-{site.name}"
    image = site / "images" / "abc.sif"
    assert command.startswith(f"{image} | {guard} python -m pampa_photos {profile.command} ")
    assert f"--model {profile.arg or name} --model-dir {model} --budget-minutes 220" in command
    recorded = f"--gpu-memory-gb 44 --code-commit {COMMIT}"
    assert (recorded in command) == (profile.command == "caption")


def test_a_worker_leaves_only_the_shared_image_on_the_node(site: Path) -> None:
    run(site, "lfm", built=f"lfm-{COMMIT}")
    assert (site / "images/abc.sif").exists()
    assert not list(Path("/tmp").glob(f"pampa-*{site.name}"))
    assert not list(Path("/dev/shm").glob(f"pampa-*{site.name}"))


def test_a_node_with_a_small_disk_keeps_the_image_in_memory_until_the_job_ends(site: Path) -> None:
    status, calls = run(site, "lfm", built=f"lfm-{COMMIT}", free="small")
    assert status == 0
    assert calls[0] == f"pull /dev/shm/pampa-test-{site.name}/images/abc.sif.partial"
    assert not list(Path("/dev/shm").glob(f"pampa-*{site.name}"))


def test_a_worker_stops_when_ci_has_not_built_its_image(site: Path) -> None:
    assert run(site, "lfm", built="another") == (5, [])
