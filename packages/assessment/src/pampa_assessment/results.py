"""The headline results table: every score of every published pool, in one table.

Each pool folder scores its texts three ways, each in its own table: the language model
(``llm/metrics.parquet``), the nearest neighbours of each text (``knn/metrics.parquet``) and of each place
(``knn_places/metrics.parquet``), both tested on the held-out regions. ``RESULTS`` (in ``publish``) stacks
them, one row per pool, method, k and level, so a reader finds every headline number in one config. The
language model's rows are those of its largest sample (its learning-curve prefixes stay in the folder's own
table), and the places' are those of every place size (``bucket`` "all"). Every other table stays in its
folder, as files.
"""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, cast

import polars as pl
from pampa_common import layout
from pampa_common.hub import CommitOperationAdd

from pampa_assessment.configs import TAGS, tagged
from pampa_assessment.layout import KNN_DIR, LLM_METRICS, METRICS, PLACES_DIR, SUMMARY
from pampa_assessment.publish import RESULTS

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

ALL_PLACES = "all"
# (method, table in the pool folder), in the order the table lists them.
METHODS = (("llm", LLM_METRICS), ("knn", f"{KNN_DIR}/{METRICS}"), ("knn_places", f"{PLACES_DIR}/{METRICS}"))
SCORES = tuple(f"{metric}{end}" for metric in ("micro_f1", "macro_f1") for end in ("", "_low", "_high"))
COLUMNS = (
    *TAGS,
    "method",
    "k",
    "level",
    "texts",
    *SCORES,
    "baseline",
    *(f"baseline_{score}" for score in SCORES),
    "labels",
)


def results(root: Path, pools: Iterable[str]) -> pl.DataFrame:
    """Return the scores of each pool folder under ``root``, by method, k and level.

    A method whose table a pool does not have is left out of that pool's rows.
    """
    frames = [
        _rows(method, tagged(pl.read_parquet(path), f"{pool}/{table}", _summary(root / pool)))
        for pool in pools
        for method, table in METHODS
        if (path := root / pool / table).exists()
    ]
    return pl.concat(frames) if frames else pl.DataFrame()


def _summary(folder: Path) -> dict[str, str]:
    """Return a pool folder's ``summary.json``, which ``tagged`` reads the run's inputs from."""
    return cast("dict[str, str]", json.loads((folder / SUMMARY).read_text(encoding="utf-8")))


def _rows(method: str, table: pl.DataFrame) -> pl.DataFrame:
    """Return one method's table in the ``COLUMNS`` of the results."""
    if "prefix" in table.columns:
        table = table.filter(pl.col("prefix") == pl.col("prefix").max())
    if "bucket" in table.columns:
        table = table.filter(pl.col("bucket") == ALL_PLACES)
    k = pl.col("k") if "k" in table.columns else pl.lit(None, dtype=pl.Int64).alias("k")
    return table.with_columns(pl.lit(method).alias("method"), k, pl.col("sentences").alias("texts")).select(
        COLUMNS
    )


def results_operation(root: Path, pools: Iterable[str]) -> CommitOperationAdd:
    """Return the upload of ``RESULTS`` from the pools under ``root``, ``code_commit`` in its footer."""
    buffer = io.BytesIO()
    results(root, pools).write_parquet(buffer, metadata={"code_commit": layout.code_commit()})
    return CommitOperationAdd(RESULTS, buffer.getvalue())
