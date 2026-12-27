"""Refreshing the live root card from the folders already on the Hub."""

import json
from dataclasses import asdict
from pathlib import Path

import polars as pl
import pytest

from pampa_assessment import settings
from pampa_assessment.layout import LLM_METRICS
from pampa_assessment.legend import Legend
from pampa_assessment.neighbours.knn import CARD_K
from pampa_assessment.publish.root_card import (
    SMALL_FILES,
    broken_links,
    checked,
    hub_variant,
    in_folder,
    orphan_figures,
)
from pampa_assessment.score.balanced import BALANCED
from pampa_assessment.score.held_out import write_held_out
from pampa_assessment.score.scoring import score_prefixes, summarize
from support import gap_table, knn_results, make_results


def write_folder(folder: Path, legend: Legend) -> None:
    """Write one pool's folder as the Hub holds it: the model's scores and KNN."""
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


def test_a_hub_folder_reads_back_as_its_pool(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path / "worldcover/photos/gemma4", legend)

    pool = hub_variant(tmp_path / "worldcover/photos/gemma4")

    assert (pool.landuse, pool.task, pool.unit, pool.captioner, pool.pool) == (
        "photos",
        "worldcover",
        "photo",
        "gemma4",
        7,
    )
    assert pool.knn is not None


def test_a_folder_keeps_every_field_of_its_record(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/matched/gemma4"
    write_folder(folder, legend)
    record = json.loads((folder / "summary.json").read_text())
    record |= {"labelling_round": "gemma4-e4b-p2fb4856", "sentences": "matched"}
    (folder / "summary.json").write_text(json.dumps(record), encoding="utf-8")

    pool = hub_variant(folder)

    assert (pool.labelling_round, pool.sentences) == ("gemma4-e4b-p2fb4856", "matched")
    assert pool.knn is not None
    assert pool.knn.regions.equals(knn_results().regions)
    assert (pool.held_out, pool.balanced) == (None, None)


def test_an_older_record_is_an_english_sentence_run_of_the_first_round(
    tmp_path: Path, legend: Legend
) -> None:
    write_folder(tmp_path, legend)
    record = json.loads((tmp_path / "summary.json").read_text())
    kept = {key: record[key] for key in ("landuse", "pool", "summary")}
    (tmp_path / "summary.json").write_text(json.dumps(kept), encoding="utf-8")

    pool = hub_variant(tmp_path)

    assert pool.labelling_round == settings.DEFAULT_ROUND
    assert (pool.task, pool.unit, pool.captioner) == ("eunis", "sentence", "")
    assert pool.sentences == "original"


def test_a_folder_reads_its_held_out_and_balanced_scores(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path, legend)
    scores = pl.DataFrame({"level": [1], "micro_f1": [0.5]})
    (tmp_path / BALANCED).parent.mkdir(parents=True)
    scores.write_parquet(tmp_path / BALANCED)
    write_held_out(tmp_path, scores.with_columns(level=pl.lit(2)))

    pool = hub_variant(tmp_path)

    assert pool.balanced is not None
    assert pool.held_out is not None
    assert (pool.balanced["level"][0], pool.held_out["level"][0]) == (1, 2)


def test_a_folder_without_neighbours_has_none(tmp_path: Path, legend: Legend) -> None:
    write_folder(tmp_path, legend)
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


def test_a_hub_folder_reads_back_its_location_gap(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend)
    (folder / "location").mkdir()
    gap_table((0.1, 0.06), (0.01, 0.02)).write_parquet(folder / "location" / "gap.parquet")

    pool = hub_variant(folder)

    assert "*/location/gap.parquet" in SMALL_FILES
    assert pool.location is not None
    assert pool.location.height == 2
    assert pool.location_metrics is None


def test_a_hub_folder_reads_back_its_location_scores_at_every_k(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend)
    (folder / "location").mkdir()
    knn_results().metrics.write_parquet(folder / "location" / "metrics.parquet")

    pool = hub_variant(folder)

    assert "*/location/metrics.parquet" in SMALL_FILES
    assert pool.location_metrics is not None
    assert sorted(pool.location_metrics["k"].unique()) == [CARD_K, 50]


def test_links_to_missing_files_and_unlinked_figures_are_found() -> None:
    card = (
        "![Hero](assets/pipeline.svg)\n[a](eunis/x/README.md) [b](https://example.org/y.png) [c](#results)\n"
        "![Gone](assets/landscape/scores.png)\n"
    )
    files = [
        "assets/pipeline.svg",
        "eunis/x/README.md",
        "assets/quality/orphan.png",
        "eunis/x/assets/map.png",
    ]

    assert broken_links(card, files) == ["assets/landscape/scores.png"]
    assert orphan_figures(card, files) == ["assets/quality/orphan.png"]
