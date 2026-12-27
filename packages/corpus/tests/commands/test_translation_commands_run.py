"""The commands that translate and embed a pull request's new sentences, up to the last commit."""

from __future__ import annotations

import json

import polars as pl
from release import REPO, shard

PULL = "refs/pr/1"
FRENCH = shard("data/wikipedia/fra_Latn")


def table(hub, path: str, revision: str = PULL) -> pl.DataFrame:
    """A file of a pull request."""
    return pl.read_parquet(hub.read(REPO, path, revision))


def test_the_new_rows_are_translated_then_embedded(published, run, tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    (model / "model.bin").touch()
    run("translate-upload-model", model)
    run("translate-plan", "--pr", 1, "--workers", 1, "--scratch", tmp_path / "plan")
    assert json.loads(run("translate-pending"))[0]["remaining"] == 2
    assert "2 shards translated\n" in run("translate-work", "--scratch", tmp_path / "work")
    run("translate-fill", "--pr", 1, "--out", tmp_path / "out", "--scratch", tmp_path / "fill")
    french = table(published, FRENCH)
    assert french["text_en"].to_list()[-3:] == [f"UNE NOUVELLE FOREST {i}." for i in range(3)]

    run("embed-plan", "--pr", 1, "--scratch", tmp_path / "embed-plan")
    assert json.loads(run("embed-pending"))[0]["remaining"] > 0
    run("embed-work", "--scratch", tmp_path / "embed")
    run("embed-fill", "--pr", 1, "--scratch", tmp_path / "embed-fill")
    for folder, vectors in (("embeddings", 174), ("embeddings_en", 89)):
        files = [path for path in published.files(REPO, PULL) if path.startswith(f"{folder}/")]
        assert sum(table(published, path).height for path in files) == vectors


def test_a_unit_is_planned_once(published, run, tmp_path):
    options = ("translate-plan", "--pr", 1, "--workers", 1, "--unit", "wikipedia-deu_Latn", "--scratch")
    assert "planned" in run(*options, tmp_path / "first")
    assert "planned fra_Latn" not in run(*options, tmp_path / "again")
