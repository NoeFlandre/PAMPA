"""The held-out texts scored per source: as sampled, and with the same mix of classes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl
import pytest

from pampa_assessment.neighbours.knn import CARD_K, with_parent
from pampa_assessment.publish.sources import TAGS, TEXT_SOURCES, scores_per_source
from pampa_assessment.score.metrics import label_counts, score
from pampa_assessment.score.scoring import label_sets
from pampa_assessment.score.sources import METHODS, SCHEMA, SOURCES, source_scores
from support import cell

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend

PLACES = ("paris", "rome", "oslo")
GOLD = (["URBAN"], ["MA211"], ["URBAN"], ["MA22"], ["URBAN", "MA2"])


def held_out(texts: int = 60, places: tuple[str, ...] = PLACES) -> pl.DataFrame:
    """Held-out texts of the four sources in turn, with an answer of each method."""
    gold = [GOLD[i % len(GOLD)] for i in range(texts)]
    return pl.DataFrame(
        {
            "source": [SOURCES[i % len(SOURCES)] for i in range(texts)],
            "parent": [cell(places[i % len(places)]) for i in range(texts)],
            "gold_identifiers": gold,
            "location": [["URBAN"]] * texts,
            "knn": [gold[i] if i % 3 else ["MA2"] for i in range(texts)],
            "llm": [gold[i] if i % 2 else ["URBAN"] for i in range(texts)],
        }
    )


def rows_of(scores: pl.DataFrame, mix: str, method: str) -> dict[str, dict[str, float]]:
    """The rows of one mix and one method, by source."""
    chosen = scores.filter((pl.col("mix") == mix) & (pl.col("method") == method))
    return {row["source"]: row for row in chosen.to_dicts()}


def test_every_source_is_scored_as_sampled_and_the_large_ones_at_one_mix(legend: Legend) -> None:
    scores = source_scores(held_out(), legend)
    for method in METHODS:
        assert list(rows_of(scores, "sampled", method)) == ["all", *SOURCES]
        assert list(rows_of(scores, "same", method)) == ["wikipedia", "website", "osm_description"]
    assert scores.height == 8 * len(METHODS)


@pytest.mark.parametrize("method", ["location", "knn", "llm"])
def test_a_source_as_sampled_has_the_plain_scores_of_its_texts(legend: Legend, method: str) -> None:
    texts = held_out()
    found = rows_of(source_scores(texts, legend), "sampled", method)
    for source, group in [("all", texts), *((name, texts.filter(source=name)) for name in SOURCES)]:
        gold, predicted = (
            [legend.roll_up(labels, 1) for labels in label_sets(group[column])]
            for column in ("gold_identifiers", method)
        )
        plain = score(label_counts(gold, predicted))
        assert found[source]["texts"] == found[source]["texts_weighted"] == group.height
        assert found[source]["micro_f1"] == pytest.approx(plain.micro_f1)
        assert found[source]["macro_f1"] == pytest.approx(plain.macro_f1)


def test_the_majority_class_as_sampled_is_the_most_common_finest_class_of_the_source(legend: Legend) -> None:
    texts = held_out(4).with_columns(source=pl.lit("wikipedia"), gold_identifiers=pl.Series(
        [["MA211"], ["MA22"], ["URBAN"], ["URBAN"]]
    ))  # fmt: skip
    others = held_out().filter(pl.col("source") != "wikipedia")
    majority = rows_of(source_scores(pl.concat([texts, others]), legend), "sampled", "majority")
    # At level 1 both classes hold two texts. At the finest level URBAN leads.
    assert majority["wikipedia"]["micro_f1"] == pytest.approx(0.5)
    assert majority["wikipedia"]["macro_f1"] == pytest.approx((2 / 3) / 2)


def test_at_one_mix_the_majority_class_scores_the_same_on_every_source(legend: Legend) -> None:
    texts = held_out().filter((pl.col("source") != "website") | (pl.int_range(pl.len()) % 5 != 0))
    scores = source_scores(texts, legend)
    raw, same = (
        {round(row["micro_f1"], 6) for row in rows_of(scores, mix, "majority").values()}
        for mix in ("sampled", "same")
    )
    assert len(raw) > 1
    assert len(same) == 1


def test_a_class_set_that_a_source_lacks_weighs_nothing(legend: Legend) -> None:
    lacking = (pl.col("source") == "website") & (pl.col("gold_identifiers").list.len() == 2)
    texts = held_out().filter(~lacking)
    found = rows_of(source_scores(texts, legend), "same", "knn")
    assert found["website"]["texts_weighted"] == found["website"]["texts"]
    assert found["wikipedia"]["texts_weighted"] < found["wikipedia"]["texts"]


def test_the_gap_is_taken_to_wikipedia(legend: Legend) -> None:
    scores = source_scores(held_out(), legend)
    for mix in ("sampled", "same"):
        found = rows_of(scores, mix, "knn")
        assert found["wikipedia"]["micro_f1_gap"] is None
        for source in ("website", "osm_description"):
            for metric in ("micro_f1", "macro_f1"):
                gap = found[source][metric] - found["wikipedia"][metric]
                assert found[source][f"{metric}_gap"] == pytest.approx(gap)
                assert found[source][f"{metric}_gap_low"] <= found[source][f"{metric}_gap_high"]
    assert rows_of(scores, "sampled", "knn")["all"]["micro_f1_gap"] is None
    assert rows_of(scores, "sampled", "knn")["wikivoyage"]["micro_f1_gap"] is None


def test_the_intervals_resample_the_regions_not_the_texts(legend: Legend) -> None:
    one = source_scores(held_out(places=("rome",)), legend)
    three = source_scores(held_out(), legend)
    # A single region is drawn whole each time: nothing varies.
    assert (one["micro_f1_high"] - one["micro_f1_low"]).max() == pytest.approx(0)
    assert rows_of(three, "sampled", "knn")["all"]["micro_f1_low"] < 1
    assert (three["micro_f1_high"] - three["micro_f1_low"] > 0.01).any()


def test_every_source_is_scored_on_the_same_draws_of_the_regions(legend: Legend) -> None:
    texts = held_out().filter(source="wikipedia")
    copies = [texts.with_columns(source=pl.lit(source)) for source in SOURCES]
    found = rows_of(source_scores(pl.concat(copies), legend), "same", "knn")["website"]
    assert (found["micro_f1_gap"], found["micro_f1_gap_low"], found["micro_f1_gap_high"]) == (0, 0, 0)
    assert found["micro_f1_low"] < found["micro_f1_high"]


def test_the_scores_are_the_same_every_time_and_of_the_first_level(legend: Legend) -> None:
    scores = source_scores(held_out(), legend)
    assert scores.equals(source_scores(held_out(), legend))
    assert set(scores["level"]) == {1}


POOL = "eunis/sentences/yes/lfm25"
TRAIN = 10  # the texts of a pool outside the test region


def write_pool(root: Path, sources: list[str | None]) -> None:
    """Write a pool: its first ``TRAIN`` texts lie in Rome, the others in Paris, the test region."""
    ids = [f"s{i}" for i in range(len(sources))]
    gold = [GOLD[i % len(GOLD)] for i in range(len(ids))]
    places = ["rome" if i < TRAIN else "paris" for i in range(len(ids))]
    texts = pl.DataFrame({"id": ids, "text": ids, "gold_identifiers": gold, "predicted": gold})
    tables = {
        "llm/predictions": texts.with_columns(cell=pl.Series([cell(place) for place in places])),
        "knn/regions": with_parent(pl.DataFrame({"cell": [cell("rome"), cell("paris")]})).with_columns(
            test=pl.Series([False, True])
        ),
    }
    for method in ("knn", "location"):
        tables[f"{method}/predictions"] = texts[TRAIN:].select("id", "predicted", k=pl.lit(CARD_K))
    for name, table in tables.items():
        path = root / POOL / f"{name}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(path)
    summary = dict.fromkeys(("labelling_round", "source_revision", "model", "model_revision"), "one")
    (root / POOL / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    known = pl.DataFrame({"id": ids, "source": sources}).drop_nulls()
    (root / TEXT_SOURCES).parent.mkdir()
    known.write_parquet(root / TEXT_SOURCES)


def test_each_row_says_how_many_training_texts_come_from_its_source(tmp_path: Path, legend: Legend) -> None:
    # Of the ten training texts, seven are of Wikipedia and three of a website.
    write_pool(tmp_path, [*["wikipedia"] * 7, *["website"] * 3, *SOURCES * 5])
    scores = scores_per_source(tmp_path, [POOL], {"eunis": legend})
    counts = dict(scores.select("source", "training_texts").unique().iter_rows())
    assert counts == {"all": 10, "wikipedia": 7, "website": 3, "osm_description": 0, "wikivoyage": 0}


def test_each_row_leads_with_its_pool_and_only_the_neighbours_have_a_k(
    tmp_path: Path, legend: Legend
) -> None:
    write_pool(tmp_path, [*["wikipedia"] * 10, *SOURCES * 5])
    scores = scores_per_source(tmp_path, [POOL], {"eunis": legend})
    first = [*TAGS, "mix", "source", "training_texts", "method", "k"]
    assert scores.columns == [*first, *(name for name in SCHEMA if name not in first)]
    ks = dict(scores.select("method", "k").unique().iter_rows())
    assert ks == {"majority": None, "llm": None, "knn": CARD_K, "location": CARD_K}


def test_a_text_without_a_known_source_still_counts_among_all(tmp_path: Path, legend: Legend) -> None:
    write_pool(tmp_path, [*["wikipedia"] * 10, *SOURCES * 5, None])
    found = rows_of(scores_per_source(tmp_path, [POOL], {"eunis": legend}), "sampled", "llm")
    assert found["all"]["texts"] == 21
    assert sum(found[source]["texts"] for source in SOURCES) == 20


@pytest.mark.parametrize("table", [TEXT_SOURCES, f"{POOL}/knn/predictions.parquet"])
def test_a_text_listed_twice_is_refused(tmp_path: Path, legend: Legend, table: str) -> None:
    write_pool(tmp_path, [*["wikipedia"] * 10, *SOURCES * 5])
    rows = pl.read_parquet(tmp_path / table)
    pl.concat([rows, rows.tail(1)]).write_parquet(tmp_path / table)
    with pytest.raises(pl.exceptions.ComputeError, match="join keys did not fulfill"):
        scores_per_source(tmp_path, [POOL], {"eunis": legend})
