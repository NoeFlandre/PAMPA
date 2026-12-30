"""The commands that rework the published results: each reads them once and opens one pull request."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl
import pytest
import world
from corpus import parquet
from pampa_common.card_check import types
from pools import root_of, roots

from pampa_assessment import settings
from pampa_assessment.cli.published import HELD_OUT_INPUTS, POLYGON_TABLES
from pampa_assessment.layout import BALANCED, LLM_HELD_OUT, LLM_PREDICTIONS, MAP, ROOT_POOLS, SUMMARY
from pampa_assessment.publish.comparison.figures import TEXTS_FIGURE
from pampa_assessment.publish.pools import CAPTIONER_SCORES, HERO
from pampa_assessment.publish.root_card import RESULTS as RESULTS_TABLE
from pampa_assessment.publish.sources import SOURCE_SCORES, TEXT_SOURCES, source_pools
from pampa_assessment.score.sources import SOURCES
from pampa_assessment.tables import DATASET

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping

RESULTS = settings.RESULTS_DATASET
SENTENCES = [pool for pool in ROOT_POOLS if "/sentences/" in pool]
FEW = ("eunis/sentences/yes/lfm25", "worldcover/photos/gemma4")
SPOILT = b"spoilt"


def tables(path: str, pools: Collection[str] = ROOT_POOLS) -> set[str]:
    """The file `path` of each pool."""
    return {f"{pool}/{path}" for pool in pools}


def spoil(hub, changes: Mapping[str, bytes | None], pools: Collection[str] = ROOT_POOLS) -> None:
    """Publish the results again with only these `pools`, and with `changes` in place of some files.

    A file changed to None is gone.
    """
    others = tuple(f"{pool}/" for pool in set(ROOT_POOLS) - set(pools))
    kept = {path: hub.read(RESULTS, path) for path in hub.files(RESULTS) if not path.startswith(others)}
    hub.publish(RESULTS, {path: file for path, file in {**kept, **changes}.items() if file is not None})


@pytest.fixture
def changed(results, run):
    """Run a command, and return the files its pull request adds, changes or deletes."""

    def call(*args: object) -> set[str]:
        opened = len(results.pull_requests(RESULTS))
        run(*args)
        before, pulls = results.files(RESULTS), results.pull_requests(RESULTS)
        assert len(pulls) == opened + 1
        after = results.files(RESULTS, pulls[-1])
        return {path for path in {*before, *after} if before.get(path) != after.get(path)}

    return call


def test_publish_comparison_publishes_every_pool_and_the_drawing(results):
    held = results.files(RESULTS)
    for name in (MAP, *HELD_OUT_INPUTS):
        assert tables(name) <= set(held)
    assert HERO in held


def test_publish_comparison_leaves_the_card_written_by_hand(changed, every_pool, results):
    lost = f"{FEW[0]}/{SUMMARY}"
    spoil(results, {lost: SPOILT, "README.md": b"# Reviewed by hand"})
    assert changed("publish-comparison", *roots(every_pool)) == {lost}


def test_held_out_scores_go_to_every_pool(changed, tmp_path):
    assert changed("held-out", "--folder", tmp_path / "copy") == tables(LLM_HELD_OUT)


def test_a_pool_without_neighbours_gets_no_held_out_scores(changed, results, tmp_path):
    without, *others = ROOT_POOLS
    spoil(results, {f"{without}/knn/predictions.parquet": None})
    assert changed("held-out", "--folder", tmp_path / "copy") == tables(LLM_HELD_OUT, others)


def test_balanced_scores_go_to_every_sentence_pool(changed, tmp_path):
    assert changed("balanced", "--folder", tmp_path / "copy") == tables(BALANCED, SENTENCES)


def test_balanced_neighbours_prints_the_gap_of_each_pair_and_publishes_nothing(results, run, tmp_path):
    opened = len(results.pull_requests(RESULTS))
    printed = run("balanced-neighbours", "--folder", tmp_path / "copy")
    gaps = pl.DataFrame([json.loads(line) for line in printed.splitlines() if line.startswith("{")])
    assert gaps.select("task", "labeller", "reference", "group").rows() == [
        (task, labeller, *pair)
        for task in ("eunis", "worldcover")
        for labeller in ("lfm25", "gemma4")
        for pair in (("no", "yes"), ("matched", "translated"))
    ]
    assert gaps["gap"].to_list() == pytest.approx(
        (gaps["micro_f1"] - gaps["reference_f1"]).to_list(), abs=1e-3
    )
    assert len(results.pull_requests(RESULTS)) == opened


def test_captioners_compares_them_on_both_maps(changed, results, tmp_path):
    assert changed("captioners", "--folder", tmp_path / "copy") == {CAPTIONER_SCORES}
    table = pl.read_parquet(results.read(RESULTS, CAPTIONER_SCORES, results.pull_requests(RESULTS)[-1]))
    assert set(table["task"]) == {"eunis", "worldcover"}
    [described] = [table for table in DATASET.tables if table.config == "captioners"]
    assert described.differences(types(table.schema.items())) == []


def test_sources_scores_the_land_use_sentences_per_source(changed, located, results, tmp_path):
    """The Corpus of the tests has one source: its texts are shared out among the four."""
    corpus = {
        path: results.read(settings.SOURCE_DATASET, path) for path in results.files(settings.SOURCE_DATASET)
    }
    [(english, rows)] = [
        (path, file) for path, file in corpus.items() if path.startswith("data/website/eng_Latn")
    ]
    texts = pl.read_parquet(rows).with_columns(turn=pl.int_range(pl.len()) // 2 % len(SOURCES))
    del corpus[english]
    for turn, source in enumerate(SOURCES):
        corpus[english.replace("website", source)] = parquet(texts.filter(turn=turn).drop("turn"))
    results.publish(settings.SOURCE_DATASET, corpus, tags=(settings.SOURCE_DATASET_REVISION,))

    located(source_pools())

    assert changed("sources", "--folder", tmp_path / "copy") == {SOURCE_SCORES, TEXT_SOURCES}
    scores = pl.read_parquet(tmp_path / "copy" / SOURCE_SCORES)
    assert scores.group_by("task", "labelling_round").len()["len"].to_list() == [32] * 4
    assert set(scores["source"]) == {"all", *SOURCES}


def test_polygon_ids_takes_the_ids_of_an_old_corpus_back(changed, located, results, tmp_path):
    """Half of the polygons go by an area id, 2 x a way's id, as in the pools made before Corpus v5.0."""
    located(SENTENCES)
    pool = FEW[0]
    llm, *places = (f"{pool}/{path}" for path in POLYGON_TABLES)
    published = {path: pl.read_parquet(results.read(RESULTS, path)) for path in (llm, *places)}
    number = pl.col("polygon_id").str.strip_prefix("way/").cast(pl.Int64)
    old = pl.when(number % 4 == 0).then("way/" + (number * 2).cast(pl.String)).otherwise("polygon_id")
    spoilt = {llm: published[llm].with_columns(polygon_id=old)}
    for path in places:
        spoilt[path] = published[path].with_columns(id=old).drop("polygon_id")
    spoil(results, {path: parquet(table) for path, table in spoilt.items()})

    assert changed("polygon-ids", "--folder", tmp_path / "copy") == {llm, *places}

    for path, table in published.items():
        assert pl.read_parquet(tmp_path / "copy" / path).drop("id").equals(table.drop("id"))
    for path in places:
        assert pl.read_parquet(tmp_path / "copy" / path)["id"].equals(spoilt[path]["id"])


def test_retag_names_the_model_of_the_tables_that_lost_it(changed, results, tmp_path):
    path = f"{FEW[0]}/knn/metrics.parquet"
    table = pl.read_parquet(results.read(RESULTS, path)).with_columns(model=pl.lit("another"))
    table.write_parquet(tmp_path / "metrics.parquet")
    spoil(results, {path: (tmp_path / "metrics.parquet").read_bytes()})
    assert changed("retag", "--folder", tmp_path / "copy") == {path}


def test_redraw_maps_draws_the_maps_that_differ(changed, results, tmp_path):
    maps = tables(MAP, FEW)
    spoil(results, dict.fromkeys(maps, SPOILT), FEW)
    assert changed("redraw-maps", "--folder", tmp_path / "maps") == maps


def test_folder_cards_writes_the_cards_and_nothing_else(changed, results, tmp_path):
    spoil(results, {f"{FEW[0]}/README.md": SPOILT})
    assert changed("folder-cards", "--folder", tmp_path / "copy") == tables("README.md")


def test_refresh_card_draws_the_figures_the_table_and_the_folder_cards(changed, results):
    spoil(results, {TEXTS_FIGURE: SPOILT, RESULTS_TABLE: SPOILT})
    written = changed("refresh-card")
    assert {TEXTS_FIGURE, RESULTS_TABLE} | tables("README.md") <= written
    assert "README.md" not in written


@pytest.fixture
def located(every_pool, results, run):
    """Publish the location baseline of some pools."""

    def call(pools: Collection[str]) -> None:
        for pool in pools:
            run("knn-geo", "--root", root_of(every_pool, pool), "--pool", pool)
            pulled = results.files(RESULTS, results.pull_requests(RESULTS)[-1])
            assert f"{pool}/location/metrics.parquet" in pulled
            results.merge(RESULTS, len(results.pull_requests(RESULTS)))

    return call


def test_the_location_baseline_is_compared_with_the_text(changed, located, tmp_path):
    located(ROOT_POOLS)
    written = changed("location-gap", "--folder", tmp_path / "gap")
    assert {path.rpartition("/")[2] for path in written} == {"gap.parquet"}
    assert tables("location/gap.parquet") <= written


def test_the_root_files_are_written_beside_a_copy(results, run, tmp_path):
    copy = tmp_path / "copy"
    for path in tables(LLM_PREDICTIONS):
        (copy / path).parent.mkdir(parents=True, exist_ok=True)
        (copy / path).write_bytes(results.read(RESULTS, path))
    run("root-files", "--folder", copy, "--version", "v9.9")
    assert "v9.9" in (copy / "CITATION.cff").read_text()
    collection = json.loads((copy / "stac" / "collection.json").read_text())
    assert collection["extent"]["spatial"]["bbox"][0][1] == pytest.approx(
        min(lat for lat, _ in world.PLACES), abs=0.01
    )
