"""Refreshing the live root card from the folders already on the Hub."""

import json
from dataclasses import asdict
from pathlib import Path

import polars as pl
import pytest

from pampa_assessment import settings
from pampa_assessment.balanced import BALANCED
from pampa_assessment.held_out import write_held_out
from pampa_assessment.layout import LLM_METRICS
from pampa_assessment.legend import Legend
from pampa_assessment.root_card import (
    broken_links,
    checked,
    hub_variant,
    in_folder,
)
from pampa_assessment.scoring import score_prefixes, summarize
from support import knn_results, make_results, place_results


def write_folder(folder: Path, legend: Legend, *, places: bool) -> None:
    """Write one pool's folder as the Hub holds it: KNN, and per place if asked."""
    rows = make_results(legend)
    (folder / "knn").mkdir(parents=True)
    (folder / "llm").mkdir()
    score_prefixes(rows, legend, prefixes=(1, 3)).write_parquet(folder / LLM_METRICS)
    record = {
        "landuse": "photos",
        "labelling_round": "lfm25-dspark-p2fb4856",
        "unit": "photo",
        "captioner": "gemma4",
        "task": "worldcover",
        "pool": 7,
        "summary": asdict(summarize(rows)),
    }
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")
    knn = knn_results()
    knn.metrics.write_parquet(folder / "knn" / "metrics.parquet")
    knn.regions.write_parquet(folder / "knn" / "regions.parquet")
    if places:
        (folder / "knn_places").mkdir()
        place_results().metrics.write_parquet(folder / "knn_places" / "metrics.parquet")


def test_a_hub_folder_reads_back_as_its_pool(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path / "worldcover/photos/gemma4", legend, places=False)

    pool = hub_variant(tmp_path / "worldcover/photos/gemma4", "worldcover/photos/gemma4")

    assert (pool.landuse, pool.task, pool.unit, pool.captioner, pool.pool) == (
        "photos",
        "worldcover",
        "photo",
        "gemma4",
        7,
    )
    assert pool.prefix == "worldcover/photos/gemma4/"
    assert pool.knn is not None
    assert pool.places is None


def test_a_hub_folder_with_places(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend, places=True)

    assert hub_variant(folder).places is not None


def test_a_folder_keeps_every_field_of_its_record(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/matched/gemma4"
    write_folder(folder, legend, places=True)
    record = json.loads((folder / "summary.json").read_text())
    record |= {"labelling_round": "gemma4-e4b-p2fb4856", "sentences": "matched", "source_revision": "abc1234"}
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")

    pool = hub_variant(folder)

    assert (pool.labelling_round, pool.sentences) == ("gemma4-e4b-p2fb4856", "matched")
    assert pool.source_revision == "abc1234"
    assert pool.prefix == "gemma4/"
    assert pool.knn is not None
    assert pool.knn.summary == {}
    assert pool.knn.regions.equals(knn_results().regions)
    assert pool.places is not None
    assert pool.places.summary == {}
    assert pool.places.metrics.equals(place_results().metrics)
    assert (pool.held_out, pool.balanced) == (None, None)


def test_an_older_record_is_an_english_sentence_run_of_the_first_round(
    tmp_path: Path, legend: Legend
) -> None:
    write_folder(tmp_path, legend, places=False)
    record = json.loads((tmp_path / "summary.json").read_text())
    kept = {key: record[key] for key in ("landuse", "pool", "summary")}
    (tmp_path / "summary.json").write_text(json.dumps(kept), encoding="utf-8")

    pool = hub_variant(tmp_path)

    assert pool.labelling_round == settings.DEFAULT_ROUND
    assert (pool.task, pool.unit, pool.captioner) == ("eunis", "sentence", "")
    assert (pool.sentences, pool.source_revision) == ("original", "")


def test_a_folder_reads_its_held_out_and_balanced_scores(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path, legend, places=False)
    scores = pl.DataFrame({"level": [1], "micro_f1": [0.5]})
    (tmp_path / BALANCED).parent.mkdir(parents=True)
    scores.write_parquet(tmp_path / BALANCED)
    write_held_out(tmp_path, scores.with_columns(level=pl.lit(2)))

    pool = hub_variant(tmp_path)

    assert pool.balanced is not None
    assert pool.held_out is not None
    assert (pool.balanced["level"][0], pool.held_out["level"][0]) == (1, 2)


def test_a_folder_without_neighbours_has_none(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path, legend, places=False)
    (tmp_path / "knn" / "metrics.parquet").unlink()

    assert hub_variant(tmp_path).knn is None


def test_a_mail_address_is_not_a_file_of_the_repository() -> None:
    card = "[Write](mailto:a@example.org), [read](https://example.org/x.md) or [see](a/b.md#part)."
    assert broken_links(card, []) == ["a/b.md"]


def test_every_problem_of_the_card_is_named() -> None:
    with pytest.raises(ValueError, match=r"^no such file: a\.md; not on the card: assets/b\.png$"):
        checked("[a](a.md)", ["assets/b.png"])


def test_the_files_of_a_folder_are_relative_to_it() -> None:
    assert in_folder(["a/b/README.md", "a/c.md", "a/b/a/b/x.md"], "a/b") == ["README.md", "a/b/x.md"]
