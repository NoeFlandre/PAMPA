"""``scripts/g5k/knn.sh`` and ``knn_geo.sh``: the commands they run on the node-local copy of a root, and
what comes home."""

import shutil
import subprocess
from pathlib import Path

import pytest
from pampa_common import harrier

G5K = Path(__file__).parents[2] / "scripts" / "g5k"
# A stand-in for common.sh: no image, a copy for rsync (not installed everywhere the tests run), and each
# command logs itself and writes what the real one would.
FAKE_COMMON = f"""
start_image() {{ :; }}
in_image() {{  # python: the embedding model; hf download ID --revision REV --local-dir DIR: logs, makes DIR
  case "$1" in
    python) echo "{harrier.MODEL} {harrier.REVISION}" ;;
    hf) echo "$3 $5 $(basename "$7")" >> "$LOG.models" && mkdir -p "$7" ;;
  esac
}}
rsync() {{  # rsync -a SOURCE DEST: a folder SOURCE/ copies its contents
  if [ -d "$2" ]; then mkdir -p "$3" && cp -a "$2/." "$3"; else cp -a "$2" "$3"; fi
}}
pampa-assessment() {{
  echo "$1" >> "$LOG"
  root="${{@: -1}}"
  case "$1" in
    knn-embed) echo '{{}}' > "$root/embedded.json" ;;
    knn) mkdir -p "$root/knn" && touch "$root/knn/metrics.parquet" ;;
    knn-places) mkdir -p "$root/knn_places" && touch "$root/knn_places/metrics.parquet" ;;
    knn-geo) ls "$root" > "$LOG.staged" ;;
  esac
}}
"""


@pytest.fixture
def home(tmp_path: Path) -> Path:
    scripts = tmp_path / "code" / "scripts" / "g5k"
    scripts.mkdir(parents=True)
    for name in ("knn.sh", "knn_geo.sh", "stage.sh"):
        shutil.copy(G5K / name, scripts / name)
    (scripts / "common.sh").write_text(FAKE_COMMON)
    root = tmp_path / "root"
    root.mkdir()
    for name in ("order.parquet", "legend.parquet", "variant.json", "pool.parquet"):
        (root / name).touch()
    return tmp_path


def knn_sh(home: Path, *commands: str, script: str = "knn.sh") -> list[str]:
    """Run a job script with ``commands``; return the commands it ran, in order."""
    log = home / "log"
    env = {
        "PATH": "/usr/bin:/bin",
        "ROOT": str(home / "root"),
        "BASE": str(home / "base"),
        "OAR_JOB_ID": str(home.name),
        "LOG": str(log),
    }
    path = home / "code" / "scripts" / "g5k" / script
    subprocess.run(["bash", str(path), *commands], env=env, check=True)
    return log.read_text().split()


def test_knn_sh_runs_both_searches_by_default(home: Path) -> None:
    assert knn_sh(home) == ["knn-vectors", "knn-embed", "knn", "knn-places"]
    assert (home / "root" / "knn_places" / "metrics.parquet").exists()


def test_knn_sh_downloads_the_embedding_model_at_its_pinned_revision(home: Path) -> None:
    knn_sh(home)
    assert (home / "log.models").read_text().split() == [
        harrier.MODEL,
        harrier.REVISION,
        "harrier",
    ]


def test_knn_geo_sh_runs_the_baseline_on_the_staged_sample_and_brings_nothing_home(home: Path) -> None:
    before = sorted(path.name for path in (home / "root").iterdir())
    assert knn_sh(home, "--pool", "eunis/sentences/yes/lfm25", script="knn_geo.sh") == ["knn-geo"]
    staged = (home / "log.staged").read_text().split()
    assert staged == ["legend.parquet", "order.parquet", "variant.json"]
    assert sorted(path.name for path in (home / "root").iterdir()) == before
