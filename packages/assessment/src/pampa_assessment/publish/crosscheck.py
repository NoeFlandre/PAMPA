"""Check that the published pools agree with their answers, with each other and with the root card.

``checks`` is what ``pampa-assessment crosscheck`` runs on a local copy of the dataset (see
``pampa_common.crosscheck``). Every score is computed again from the published answers, by the code
that computed it first, bootstrap intervals included.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from functools import partial
from typing import TYPE_CHECKING, Any

import polars as pl
from pampa_common.crosscheck import Check, differences, unsaid

from pampa_assessment import contracts
from pampa_assessment.answer.pipeline import Generation, interpret
from pampa_assessment.layout import (
    GEO_DIR,
    GEO_PLACES_DIR,
    KNN_DIR,
    LLM_HELD_OUT,
    LLM_METRICS,
    LLM_PREDICTIONS,
    METRICS,
    PLACES_DIR,
    PREDICTIONS,
    ROOT_POOLS,
    SUMMARY,
)
from pampa_assessment.neighbours.knn import KS, score_knn, with_parent
from pampa_assessment.neighbours.location import GAP, GAPS, gap
from pampa_assessment.neighbours.places import score_places
from pampa_assessment.publish.captioners import INPUTS, captioner_scores
from pampa_assessment.publish.comparison.headline import held_out_texts, sample_sizes, text_takeaways
from pampa_assessment.publish.pools import CAPTIONER_SCORES, RESULTS
from pampa_assessment.publish.results import results
from pampa_assessment.publish.root_card import REGIONS, hub_variant
from pampa_assessment.publish.sources import SOURCE_SCORES, TEXT_SOURCES, scores_per_source, source_pools
from pampa_assessment.score.balanced import BALANCED, PAIRS, balanced_scores
from pampa_assessment.score.held_out import held_out_scores
from pampa_assessment.score.scoring import score_prefixes, summarize

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from pampa_assessment.legend import Legend

    type PoolCheck = Callable[[Path, Legend], pl.DataFrame]

NEIGHBOURS = f"{KNN_DIR}/neighbours.parquet"
# The scores of each method's answers.
SCORED = {KNN_DIR: score_knn, GEO_DIR: score_knn, PLACES_DIR: score_places, GEO_PLACES_DIR: score_places}
# What tells the rows of a table of scores apart.
ROW = ("prefix", "k", "bucket", "level", "metric", "task", "labelling_round", "mix", "source", "method")
TOLERANCE = 1e-6  # between a published score and the same one computed again
READ_FROM = ("gold_codes", "raw_output", "finish_reason")  # what a row's classes are read from
READ = ("gold_identifiers", "predicted", "invalid", "parse_error")
ANSWERS = ["id", "position", "cell", "gold_identifiers", "predicted", "parse_error"]


def checks(legends: Mapping[str, Legend]) -> list[Check]:
    """Every check of the dataset; ``legends`` holds each task's classes."""
    each = partial(each_pool, legends)
    llm, methods = f"**/{LLM_PREDICTIONS}", tuple(f"**/{method}/{PREDICTIONS}" for method in SCORED)
    split = (llm, f"**/{KNN_DIR}/{REGIONS}")
    return [
        Check("every table keeps its data contract", (), contracts_broken),
        Check(
            "true and predicted classes follow from the map codes and the raw answer",
            (llm,),
            each(answers_broken),
        ),
        Check("each summary.json counts the model's answers", (llm, f"**/{SUMMARY}"), each(summary_broken)),
        Check("every method is scored against the same true classes", (llm, *methods), each(truth_broken)),
        Check(
            "the texts of the test regions, and only them, are answered at every k", split, each(split_broken)
        ),
        Check(
            "neighbours are texts of the sample outside the test regions",
            (*split, f"**/{NEIGHBOURS}"),
            each(neighbours_broken),
        ),
        Check(
            "every score is the one its answers give",
            (llm, *methods, f"**/{METRICS}", f"**/{LLM_HELD_OUT}", f"**/{GAP}"),
            each(scores_broken),
        ),
        Check(
            "the scores of each pair on shared cells are those its answers give",
            (f"**/{BALANCED}",),
            partial(balanced_broken, legends),
        ),
        Check(
            "the scores of the two captioners are those their answers give",
            (CAPTIONER_SCORES, *INPUTS),
            partial(captioners_broken, legends),
        ),
        Check("the results table holds the scores of the pools", (RESULTS,), results_broken),
        Check(
            "the scores per source are those the answers give",
            (TEXT_SOURCES, SOURCE_SCORES),
            partial(sources_broken, legends),
        ),
        Check("the root card's numbers are those of the pools", ("README.md",), card_broken),
    ]


def _legend(legends: Mapping[str, Legend], pool: str) -> Legend:
    """The classes of a pool's task, the first folder of its name."""
    return legends[pool.split("/", maxsplit=1)[0]]


def each_pool(
    legends: Mapping[str, Legend], broken: PoolCheck, pools: Sequence[str] | None = None
) -> Callable[[Path], pl.DataFrame]:
    """``broken`` over ``pools`` (none: all): the rows at fault, led by the ``folder`` they are in."""

    def everywhere(root: Path) -> pl.DataFrame:
        found = [
            broken(root / name, _legend(legends, name)).select(pl.lit(name).alias("folder"), pl.all())
            for name in pools or ROOT_POOLS
        ]
        return pl.concat(found, how="diagonal_relaxed")

    return everywhere


def contracts_broken(root: Path) -> pl.DataFrame:
    """Each problem the data contracts find in a table of the release."""
    files = sorted(root.rglob("*.parquet"))
    problems = [
        (str(file.relative_to(root)), problem) for file in files for problem in contracts.problems(file)
    ]
    return pl.DataFrame(problems, schema={"file": pl.String, "problem": pl.String}, orient="row")


def answers_broken(folder: Path, legend: Legend) -> pl.DataFrame:
    """The language model's answers whose classes do not follow from what they were read from."""
    valid = frozenset(c.identifier for c in legend.finest_classes())
    rows = pl.read_parquet(folder / LLM_PREDICTIONS, columns=["id", *READ_FROM, *READ])
    wrong = [
        (row["id"], name, str(row[name]), str(value))
        for row in rows.iter_rows(named=True)
        for name, value in _read_again(row, legend, valid).items()
        if row[name] != value
    ]
    schema = dict.fromkeys(("id", "column", "published", "again"), pl.String)
    return pl.DataFrame(wrong, schema=schema, orient="row")


def _read_again(row: dict[str, Any], legend: Legend, valid: frozenset[str]) -> dict[str, Any]:
    """The true classes of a row, from its map codes, and the predicted ones, from its raw answer."""
    read = interpret(Generation(row["raw_output"], row["finish_reason"]), valid)
    return {
        "gold_identifiers": sorted(legend.identifiers_for_codes(row["gold_codes"])),
        "predicted": list(read.identifiers),
        "invalid": list(read.invalid),
        "parse_error": read.error or "",
    }


def summary_broken(folder: Path, _legend: Legend) -> pl.DataFrame:
    """The counts of ``summary.json`` that the language model's answers do not give."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))["summary"]
    given = asdict(summarize(pl.read_parquet(folder / LLM_PREDICTIONS, columns=ANSWERS)))
    wrong = [
        (name, str(record.get(name)), str(value))
        for name, value in given.items()
        if record.get(name) != value
    ]
    return pl.DataFrame(wrong, schema=dict.fromkeys(("count", "published", "again"), pl.String), orient="row")


def _methods(folder: Path) -> list[str]:
    """The methods other than the language model that a pool has (photos are not grouped by place)."""
    return [method for method in SCORED if (folder / method).is_dir()]


def truth_broken(folder: Path, _legend: Legend) -> pl.DataFrame:
    """The texts and places whose true classes are not those the language model is scored against.

    A place without a ``polygon_id`` mixes two polygons (``polygon_ids``), so it is not compared. A polygon
    that was two places in a run can have two sets of true classes: each place must have one of them.
    """
    truth = pl.col("gold_identifiers").list.sort().list.join(", ")
    texts = pl.scan_parquet(folder / LLM_PREDICTIONS)
    keys = {KNN_DIR: "id", GEO_DIR: "id", PLACES_DIR: "polygon_id", GEO_PLACES_DIR: "polygon_id"}
    return pl.concat(
        differences(
            pl.scan_parquet(folder / method / PREDICTIONS)
            .select(pl.col(keys[method]).alias("id"), truth)
            .drop_nulls("id")
            .unique(),
            texts.select(pl.col(keys[method]).alias("id"), truth).unique(),
            on=["id", "gold_identifiers"],
            subset=True,
        ).with_columns(method=pl.lit(method))
        for method in _methods(folder)
    )


def _sample(folder: Path, *, test: bool) -> pl.DataFrame:
    """The texts of the sample inside the test regions, or outside them."""
    texts = with_parent(pl.read_parquet(folder / LLM_PREDICTIONS, columns=["id", "cell"]))
    chosen = pl.read_parquet(folder / KNN_DIR / REGIONS).filter(pl.col("test") == test)
    return texts.join(chosen, on="parent", how="semi")


def split_broken(folder: Path, _legend: Legend) -> pl.DataFrame:
    """The texts of the test regions that a method does not answer at every k, and those it should not."""
    expected = _sample(folder, test=True).select("id", k=pl.lit(list(KS))).explode("k").lazy()
    return pl.concat(
        differences(
            pl.scan_parquet(folder / method / PREDICTIONS).select("id", pl.col("k").cast(pl.Int64)),
            expected.with_columns(pl.col("k").cast(pl.Int64)),
            on=["id", "k"],
        ).with_columns(method=pl.lit(method))
        for method in (KNN_DIR, GEO_DIR)
    )


def neighbours_broken(folder: Path, _legend: Legend) -> pl.DataFrame:
    """The neighbours that are not texts of the sample outside the test regions."""
    pairs = pl.read_parquet(folder / NEIGHBOURS, columns=["id", "neighbours"]).explode("neighbours")
    return pairs.join(_sample(folder, test=False), left_on="neighbours", right_on="id", how="anti")


def _unlike(published: Path, again: pl.DataFrame) -> pl.DataFrame:
    """The scores of a table that are not those computed ``again``, one row per score."""
    keys = [name for name in ROW if name in again.columns]
    here, there = (_long(table, keys, again.columns) for table in (pl.read_parquet(published), again))
    both = here.join(there, on=[*keys, "score"], how="full", coalesce=True, suffix="_again", nulls_equal=True)
    close = (pl.col("number") - pl.col("number_again")).abs() <= TOLERANCE
    wrong = both.filter(~pl.coalesce(close, pl.col("text").eq_missing(pl.col("text_again"))))
    return wrong.select(pl.col(keys).cast(pl.String), "score", published="text", again="text_again")


def _long(table: pl.DataFrame, keys: list[str], columns: list[str]) -> pl.DataFrame:
    """One row per score, as text and as a number: a baseline is a class, the rest are counts and shares."""
    scores = pl.col([name for name in columns if name not in keys])
    return (
        table.select(*keys, scores.cast(pl.String))
        .unpivot(index=keys, variable_name="score")
        .select(*keys, "score", text="value", number=pl.col("value").cast(pl.Float64, strict=False))
    )


def scores_broken(folder: Path, legend: Legend) -> pl.DataFrame:
    """The scores of a pool that its answers do not give, intervals included."""
    model = pl.read_parquet(folder / LLM_PREDICTIONS, columns=ANSWERS)
    answers = {method: pl.read_parquet(folder / method / PREDICTIONS) for method in _methods(folder)}
    again = {
        LLM_METRICS: score_prefixes(model, legend),
        LLM_HELD_OUT: held_out_scores(model, answers[KNN_DIR], legend),
        **{f"{method}/{METRICS}": SCORED[method](rows, legend) for method, rows in answers.items()},
        **{
            f"{method}/{GAP}": gap(answers[GAPS[method]], rows, legend)
            for method, rows in answers.items()
            if method in GAPS
        },
    }
    return _all_unlike(folder, again)


def _all_unlike(root: Path, again: Mapping[str, pl.DataFrame]) -> pl.DataFrame:
    """``_unlike`` for every table of ``again``, named by its path under ``root``."""
    wrong = [_unlike(root / name, table).with_columns(table=pl.lit(name)) for name, table in again.items()]
    return pl.concat(wrong, how="diagonal_relaxed")  # a table without a score has no types


def balanced_broken(legends: Mapping[str, Legend], root: Path) -> pl.DataFrame:
    """The scores of each pair of groups, on the cells they share, that their answers do not give."""
    pairs = [
        (pool, pool.replace(f"/{first}/", f"/{second}/"))
        for first, second in PAIRS
        for pool in ROOT_POOLS
        if f"/{first}/" in pool
    ]
    return pl.concat(_all_unlike(root, _balanced_again(root, pair, legends)) for pair in pairs)


def _balanced_again(
    root: Path, pair: tuple[str, str], legends: Mapping[str, Legend]
) -> dict[str, pl.DataFrame]:
    answers = [pl.read_parquet(root / name / LLM_PREDICTIONS, columns=ANSWERS) for name in pair]
    scores = balanced_scores(*answers, _legend(legends, pair[0]))
    return {f"{name}/{BALANCED}": table for name, table in zip(pair, scores, strict=True)}


def captioners_broken(legends: Mapping[str, Legend], root: Path) -> pl.DataFrame:
    """The scores of the two captioners that their answers to the same photos do not give."""
    return _unlike(root / CAPTIONER_SCORES, captioner_scores(root, legends))


def results_broken(root: Path) -> pl.DataFrame:
    """The rows of the results table that are not a pool's, and the pools' rows it lacks."""
    published, again = pl.read_parquet(root / RESULTS), results(root, ROOT_POOLS)
    return pl.concat(
        here.join(there, on=here.columns, how="anti", nulls_equal=True).with_columns(found=pl.lit(where))
        for here, there, where in ((published, again, "table"), (again, published, "pools"))
    )


def sources_broken(legends: Mapping[str, Legend], root: Path) -> pl.DataFrame:
    """The scores per source that the answers of the pools do not give."""
    again = scores_per_source(root, source_pools(ROOT_POOLS), legends)
    return _all_unlike(root, {SOURCE_SCORES: again})


def card_broken(root: Path) -> pl.DataFrame:
    """The findings and sizes of the root card that the pools do not give."""
    pools = [hub_variant(root / name) for name in ROOT_POOLS]
    card = (root / "README.md").read_text(encoding="utf-8")
    return unsaid(card, "\n".join([held_out_texts(pools), sample_sizes(pools), text_takeaways(pools)]))
