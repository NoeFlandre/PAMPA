"""The Space's app.py: the data it downloads, with the Hub, the GPU and the query encoder replaced."""

import re
import runpy
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import huggingface_hub

APP = Path(__file__).absolute().parents[1] / "app.py"


def test_the_data_is_downloaded_at_one_exact_commit(data, tmp_path_factory, monkeypatch):
    snapshot = tmp_path_factory.mktemp("snapshot")
    shutil.copytree(data, snapshot / "explorer")
    downloads = []

    def snapshot_download(repo, **options):
        downloads.append((repo, options))
        return str(snapshot)

    monkeypatch.delenv("EXPLORER_DATA", raising=False)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setitem(sys.modules, "spaces", SimpleNamespace(GPU=lambda **_: lambda encode: encode))
    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(dtype=object, bfloat16="bfloat16", float32="float32")
    )
    model = SimpleNamespace(SentenceTransformer=lambda *_, **__: SimpleNamespace())
    monkeypatch.setitem(sys.modules, "sentence_transformers", model)
    runpy.run_path(str(APP), run_name="app")

    [(repo, options)] = downloads
    assert repo == "NoeFlandre/PAMPA-Corpus"
    assert options["allow_patterns"] == "explorer/*"
    # A full commit hash: a branch or a tag can move.
    assert re.fullmatch(r"[0-9a-f]{40}", options.get("revision") or "")
