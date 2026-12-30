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
    run("translate-plan", "--pr", 1, "--workers", 1, "--work", tmp_path / "plan")
    assert json.loads(run("translate-pending"))[0]["remaining"] == 2
    assert "2 shards translated\n" in run("translate-work", "--work", tmp_path / "work")
    run("translate-fill", "--pr", 1, "--out", tmp_path / "out", "--work", tmp_path / "fill")
    french = table(published, FRENCH)
    assert french["text_en"].to_list()[-3:] == [f"UNE NOUVELLE FOREST {i}." for i in range(3)]

    run("embed-plan", "--pr", 1, "--work", tmp_path / "embed-plan")
    assert json.loads(run("embed-pending"))[0]["remaining"] > 0
    run("embed-work", "--work", tmp_path / "embed")
    run("embed-fill", "--pr", 1, "--work", tmp_path / "embed-fill")
    for folder, vectors in (("embeddings", 174), ("embeddings_en", 89)):
        files = [path for path in published.files(REPO, PULL) if path.startswith(f"{folder}/")]
        assert sum(table(published, path).height for path in files) == vectors


def test_a_unit_is_planned_once(published, run, tmp_path):
    options = ("translate-plan", "--pr", 1, "--workers", 1, "--unit", "wikipedia-deu_Latn", "--work")
    assert "planned" in run(*options, tmp_path / "first")
    assert "planned fra_Latn" not in run(*options, tmp_path / "again")


def test_check_translations_flags_a_release_in_real_processes(run, tmp_path):
    path = tmp_path / "data" / "website" / "deu_Latn" / "train-00000-of-00001.parquet"
    rows = {
        "text": "12 ha",
        "text_en": "12 acres",
        "translation": "nllb",
        "translation_language": "deu_Latn",
        "translation_flags": ["truncated"],
    }
    path.parent.mkdir(parents=True)
    pl.DataFrame([rows]).write_parquet(path)
    printed = run("check-translations", "--folder", tmp_path, "--workers", 2)
    assert printed.splitlines()[-1] == "1 files changed"
    assert pl.read_parquet(path)["translation_flags"].to_list() == [["truncated", "unit_changed"]]
    assert [entry.name for entry in tmp_path.iterdir()] == ["data"]
