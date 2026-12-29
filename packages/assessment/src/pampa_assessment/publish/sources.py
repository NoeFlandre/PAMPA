"""The scores per source of the land-use pools of sentences, in one table.

``results/text_sources.parquet`` gives the source of each text of these pools, looked up in the Corpus once.
``results/sources.parquet`` holds the scores (``score.sources``), computed from that table and from the
published answers alone: the cross-check computes them again without the Corpus.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import polars as pl

from pampa_assessment.layout import (
    GEO_DIR,
    KNN_DIR,
    LLM_PREDICTIONS,
    PREDICTIONS,
    ROOT_POOLS,
    SUMMARY,
)
from pampa_assessment.neighbours.knn import CARD_K, split
from pampa_assessment.publish.configs import tagged
from pampa_assessment.publish.pools import RESULTS_FOLDER
from pampa_assessment.score.sources import ALL, SOURCES, source_scores

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from pampa_assessment.legend import Legend

SOURCE_SCORES = f"{RESULTS_FOLDER}sources.parquet"
TEXT_SOURCES = f"{RESULTS_FOLDER}text_sources.parquet"
REGIONS = f"{KNN_DIR}/regions.parquet"
# The published files of a pool that its scores per source are read from.
INPUTS = (SUMMARY, LLM_PREDICTIONS, REGIONS, f"{KNN_DIR}/{PREDICTIONS}", f"{GEO_DIR}/{PREDICTIONS}")
# What a row says of its pool, from the tags of the pool's tables.
TAGS = ("task", "pool", "labelling_round", "source_dataset", "source_revision")
NO_NEIGHBOURS = ("majority", "llm")


def source_pools(pools: Iterable[str] = ROOT_POOLS) -> list[str]:
    """The pools scored per source: English sentences labelled as describing land use."""
    return [pool for pool in pools if "/sentences/yes/" in pool]


def scores_per_source(root: Path, pools: Iterable[str], legends: Mapping[str, Legend]) -> pl.DataFrame:
    """Score the ``pools`` under ``root`` per source, from ``TEXT_SOURCES`` and their published answers."""
    sources = pl.read_parquet(root / TEXT_SOURCES)
    return pl.concat(
        _pool_scores(root / pool, pool, sources, legends[pool.split("/", maxsplit=1)[0]]) for pool in pools
    )


def _pool_scores(folder: Path, pool: str, sources: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """One pool's scores per source, led by what the rows say of the pool."""
    columns = ["id", "text", "cell", "gold_identifiers", "predicted"]
    sample = pl.read_parquet(folder / LLM_PREDICTIONS, columns=columns).rename({"predicted": "llm"})
    parts = split(
        sample.join(sources, on="id", how="left", validate="m:1", maintain_order="left"),
        frozenset(pl.read_parquet(folder / REGIONS).filter("test")["parent"].to_list()),
    )
    held_out = parts.test
    for method in (KNN_DIR, GEO_DIR):
        held_out = held_out.join(_answers(folder, method), on="id", validate="1:1", maintain_order="left")
    counts = dict(parts.train["source"].value_counts().iter_rows())
    training = {ALL: parts.train.height, **{source: counts.get(source, 0) for source in SOURCES}}
    k = pl.when(pl.col("method").is_in(NO_NEIGHBOURS)).then(None).otherwise(CARD_K)
    scores = source_scores(held_out, legend).with_columns(
        k=k.cast(pl.Int64), training_texts=pl.col("source").replace_strict(training, return_dtype=pl.Int64)
    )
    summary = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    led = tagged(scores, f"{pool}/{LLM_PREDICTIONS}", summary)
    return led.select(*TAGS, "mix", "source", "training_texts", "method", "k", *_rest(scores))


def _rest(scores: pl.DataFrame) -> list[str]:
    """The columns after those that tell the rows apart."""
    first = ("mix", "source", "training_texts", "method", "k")
    return [name for name in scores.columns if name not in first]


def _answers(folder: Path, method: str) -> pl.DataFrame:
    """The classes that the neighbours of ``method`` give each text, in a column of its name."""
    answers = pl.scan_parquet(folder / method / PREDICTIONS).filter(pl.col("k") == CARD_K)
    return answers.select("id", pl.col("predicted").alias(method)).collect()
