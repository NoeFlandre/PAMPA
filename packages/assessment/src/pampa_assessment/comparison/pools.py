"""What the root card reads from one pool's run, and the pools of each eval."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import polars as pl

from pampa_assessment import settings
from pampa_assessment.card import (
    pool_name,
)
from pampa_assessment.layout import LLM_METRICS, SUMMARY
from pampa_assessment.publish import (
    variant_prefix,
)
from pampa_assessment.scoring import Summary

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.card import KnnResults


@dataclass(frozen=True)
class Variant:
    """One pool's run: what the root card reads from it.

    ``knn`` and ``places`` are ``None`` for a run that only has the model experiment.
    ``places`` holds the scores per place.
    ``folder`` is the pool's folder on the Hub; empty means the land-use pool's.
    ``location`` holds its nearest neighbours by text against by location alone, per
    test text (``location.gap``), once computed, and ``location_metrics`` the location-only
    scores at every k and level, with their intervals.
    ``held_out`` holds the model's scores on the nearest neighbours' test texts alone
    (``held_out.held_out_scores``), once computed.
    ``balanced`` holds its level-1 scores against its paired group, on the cells both hold
    and at one class mix (``balanced.balanced_scores``), once computed.
    """

    landuse: str
    metrics: pl.DataFrame
    summary: Summary
    pool: int
    knn: KnnResults | None = None
    places: pl.DataFrame | None = None
    labelling_round: str = settings.DEFAULT_ROUND
    folder: str = ""
    task: str = "eunis"
    unit: str = "sentence"
    captioner: str = ""
    sentences: str = "original"
    location: pl.DataFrame | None = None
    location_metrics: pl.DataFrame | None = None
    held_out: pl.DataFrame | None = None
    balanced: pl.DataFrame | None = None

    @property
    def prefix(self) -> str:
        """Return the pool's folder, ending with a slash."""
        return self.folder or variant_prefix(self.landuse, self.labelling_round)


def scored_run(folder: Path) -> Variant:
    """Return what ``folder`` records of a run and its model's scores, without its other experiments."""
    record = json.loads((folder / SUMMARY).read_text(encoding="utf-8"))
    return Variant(
        landuse=record["landuse"],
        metrics=pl.read_parquet(folder / LLM_METRICS),
        summary=Summary(**record["summary"]),
        pool=record["pool"],
        labelling_round=record.get("labelling_round", settings.DEFAULT_ROUND),
        task=record.get("task", "eunis"),
        unit=record.get("unit", "sentence"),
        captioner=record.get("captioner", ""),
        sentences=record.get("sentences", "original"),
    )


# --- The pools of each eval ---------------------------------------------------


def eval_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return the pools of one eval, in the order given."""
    return [pool for pool in pools if pool.task == task and pool.unit == unit]


def originals(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools of sentences as written: no translated or matched."""
    return [pool for pool in eval_members(pools, task, unit) if pool.sentences == "original"]


def corpus_members(pools: list[Variant], task: str, unit: str) -> list[Variant]:
    """Return an eval's pools without the matched English controls."""
    return [pool for pool in eval_members(pools, task, unit) if pool.sentences != "matched"]


def by_landuse(pools: list[Variant], labelling_round: str) -> dict[str, Variant]:
    """Return one labelling round's pools by land-use label (``yes``, ``no``)."""
    return {pool.landuse: pool for pool in pools if pool.labelling_round == labelling_round}


# --- One pool's names and scores -------------------------------------------------


def name_of(pool: Variant) -> str:
    """Return the pool's name for the tables and maps."""
    return pool_name(
        pool.unit,
        pool.landuse,
        labelling_round=pool.labelling_round,
        captioner=pool.captioner,
        sentences=pool.sentences,
    )


def full_run(metrics: pl.DataFrame) -> pl.DataFrame:
    """Return the model's scores on the whole sample: the rows of the largest prefix."""
    return metrics.filter(pl.col("prefix") == metrics["prefix"].max())


def level_one_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores on the pool's whole sample."""
    full = full_run(pool.metrics)
    return full.filter(pl.col("level") == 1).to_dicts()[0]


def paired_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores against its paired group, on shared cells at one class mix.

    Those are ``balanced`` once computed, else the scores on the whole sample.
    """
    if pool.balanced is None:
        return level_one_row(pool)
    return pool.balanced.to_dicts()[0]


def compared_row(pool: Variant) -> dict[str, Any]:
    """Return the model's level-1 scores on the texts the nearest neighbours score.

    Those are the texts of the held-out regions once ``held_out`` is computed, else the
    whole sample.
    """
    if pool.held_out is None:
        return level_one_row(pool)
    return pool.held_out.filter(pl.col("level") == 1).to_dicts()[0]


def level_one(pool: Variant, column: str) -> float:
    """Return one of the model's level-1 scores on the pool's whole sample."""
    return float(level_one_row(pool)[column])


def rows_at_k(metrics: pl.DataFrame, k: int) -> pl.DataFrame:
    """Return the nearest neighbours' scores at one k."""
    return metrics.filter(pl.col("k") == k)
