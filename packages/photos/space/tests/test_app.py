"""The Space's app.py: the sample it downloads, with the Hub, the GPU and the query encoder replaced."""

import re
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub
from conftest import write_sample

from photos_explorer import search

APP = Path(__file__).absolute().parents[1] / "app.py"


def test_the_sample_is_downloaded_at_one_exact_commit(tmp_path, monkeypatch):
    write_sample(tmp_path / "explorer")
    downloads = []

    def snapshot_download(repo, **options):
        downloads.append((repo, options))
        return str(tmp_path)

    monkeypatch.delenv("EXPLORER_DATA", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(search, "HarrierEncoder", lambda _device: None)
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=lambda **_: lambda encode: encode))
    runpy.run_path(str(APP), run_name="app")

    [(repo, options)] = downloads
    assert repo == "NoeFlandre/PAMPA-Photos"
    assert options["allow_patterns"] == "explorer/*"
    # A full commit hash: a branch or a tag can move.
    assert re.fullmatch(r"[0-9a-f]{40}", options.get("revision") or "")
