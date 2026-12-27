"""What the root card's result charts show, as rows of points: the scores and their intervals, per pool.

``comparison.figures`` draws them; this module holds everything it computes, so the tests and the mutation
run check the numbers while the drawing stays out of both.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import polars as pl
from pampa_common.rows import rows

from pampa_assessment import settings
from pampa_assessment.neighbours.knn import KnnRow
from pampa_assessment.publish.card import EVALS
from pampa_assessment.publish.comparison.headline import knn_level_one, location_row
from pampa_assessment.publish.comparison.pools import by_landuse, compared_row, originals, paired_row
from pampa_assessment.settings import CAPTIONERS

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pampa_assessment.publish.comparison.pools import Variant

# A point: its value and the ends of its interval (equal to the value when it has none).
Point = tuple[float, float, float]
# A curve: one point per k, smallest k first.
Curve = list[tuple[int, Point]]
# A chart's rows, top first: each row's name and its points, one per series (None where it has none).
Rows = list[tuple[str, list[Point | None]]]


def signal_points(pool: Variant, metric: str) -> list[Point | None]:
    """Return the pool's majority class, location only, text neighbours and language model on ``metric``.

    All four score the same texts, those of the held-out regions, once the model's scores on them
    (``held_out``) are computed.
    """
    model, knn, location = compared_row(pool), knn_level_one(pool), location_row(pool, metric)
    return [
        _point(model, f"baseline_{metric}"),
        _flat_point(location["location"]) if location else None,
        _point(knn, metric) if knn else None,
        _point(model, metric),
    ]


def k_curves(pool: Variant, metric: str) -> list[Curve | None]:
    """Return the pool's majority class, location only, text neighbours and language model on ``metric``, per k.

    The nearest neighbours score at every k they were run at. The majority class and the language model do
    not depend on k, so their curves are flat, on the same held-out texts. A pool without
    nearest neighbours has no k, so no curve.
    """
    if pool.knn is None:
        return [None] * 4
    text = _by_k(pool.knn.metrics, metric)
    model = compared_row(pool)
    location = None if pool.location_metrics is None else _by_k(pool.location_metrics, metric)
    return [
        _flat(text, _point(model, f"baseline_{metric}")),
        location,
        text,
        _flat(text, _point(model, metric)),
    ]


def _by_k(metrics: pl.DataFrame, metric: str) -> Curve:
    """Return the level-1 ``metric`` with its interval at every k of ``metrics``."""
    level_one = rows(metrics.filter(pl.col("level") == 1).sort("k"), KnnRow)
    return [(row["k"], _point(row, metric)) for row in level_one]


def _flat(curve: Curve, point: Point) -> Curve:
    """Return ``point`` at every k of ``curve``."""
    return [(k, point) for k, _ in curve]


def landuse_rows(pools: list[Variant]) -> Rows:
    """Return the language model's micro F1 on the other and the land-use sentences, per eval and labeller."""
    rows: Rows = []
    for task, unit, _ in EVALS:
        for labelling_round in settings.LABELLER_NAMES:
            pair = by_landuse(originals(pools, task, unit), labelling_round)
            if {"yes", "no"} <= pair.keys():
                rows.append((_row_name(pair["yes"]), _pair(pair["no"], pair["yes"])))
    return rows


def translated_rows(pools: list[Variant]) -> Rows:
    """Return the language model's micro F1 on English and on translated sentences of the same cells."""
    english = {_cells(pool): pool for pool in _of_kind(pools, "matched")}
    return [
        (_row_name(run), _pair(english[_cells(run)], run))
        for run in _of_kind(pools, "translated")
        if _cells(run) in english
    ]


def _of_kind(pools: list[Variant], sentences: str) -> list[Variant]:
    return [pool for pool in pools if pool.sentences == sentences]


def _cells(pool: Variant) -> tuple[str, str]:
    """Return what a translated run and its English control share: the eval and the labeller."""
    return pool.task, pool.labelling_round


def _pair(first: Variant, second: Variant) -> list[Point | None]:
    """Return each pool's majority class and language model, level-1 micro F1, ``first`` first.

    Both are scored on the cells the two pools share, at one class mix, once computed.
    """
    both = [paired_row(pool) for pool in (first, second)]
    return [_point(row, column) for row in both for column in ("baseline_micro_f1", "micro_f1")]


def _row_name(pool: Variant) -> str:
    """Return a sentence pool's eval heading and labeller, on two lines."""
    heading = next(heading for task, unit, heading in EVALS if (task, unit) == (pool.task, pool.unit))
    return f"{heading}\n{settings.LABELLER_NAMES[pool.labelling_round]} labels"


def _flat_point(value: float) -> Point:
    """Return a score that has no interval, as its own two ends."""
    return value, value, value


def _point(row: Mapping[str, Any], column: str) -> Point:
    """Return a score and the ends of its interval."""
    return float(row[column]), float(row[f"{column}_low"]), float(row[f"{column}_high"])


def short_name(pool: Variant) -> str:
    """Return the labeller of a sentence pool, or the captioner of a photo pool."""
    if pool.unit == "photo":
        return f"{CAPTIONERS[pool.captioner][0]} captions"
    return f"{settings.LABELLER_NAMES[pool.labelling_round]} labels"
