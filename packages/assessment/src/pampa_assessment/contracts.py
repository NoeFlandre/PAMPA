"""Data contracts: what every Parquet file of a run must hold before any of it is pushed to the Hub.

Each file is a table (``llm/predictions.parquet``, ``llm/metrics.parquet``, ``knn/neighbours.parquet``,
...) whose values must keep the rules of the columns it has: an answer counted once (one row per ``id``,
and per ``k`` for the KNN), identifiers and places present, coordinates on the globe, and every score a
share between 0 and 1, with the ends of its interval in order. A column without a rule is free, so the
same contract checks every file of every pool.

``enforce`` runs before the publish commit is made, so a run that wrote broken results fails loudly
instead of publishing them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.contracts import COORDINATES, applied, broken, not_null, one_row_per, refuse, within

if TYPE_CHECKING:
    from collections.abc import Iterable
    from pathlib import Path

KEY = ("id", "k")  # an answer is counted once: one row per id, and per k for the KNN
# Shares between 0 and 1. The F1 scores come with a bootstrap interval (``<score>_low`` to ``<score>_high``),
# which a macro F1 may lie outside of (its resamples lean one way), but whose ends are in order.
SHARES = ("share", "share_of_texts", "precision", "recall", "f1")
SCORES = ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")
GAPS = ("micro_f1_gap", "macro_f1_gap")  # between two scores
RULES = (
    *not_null("id", "position", "cell", "lat", "lon"),
    *COORDINATES,
    *within(0, 1, *SHARES, *SCORES),
    *within(-1, 1, *GAPS),
)


def _intervals(columns: list[str]) -> dict[str, pl.Expr]:
    """The rule that the ends of each interval of a table of ``columns`` are in order."""
    return {
        f"{name}_low: {{}} above {name}_high": (pl.col(f"{name}_low") > pl.col(f"{name}_high")).sum()
        for name in (*SCORES, *GAPS)
        if {f"{name}_low", f"{name}_high"} <= set(columns)
    }


def problems(file: Path) -> list[str]:
    """What is wrong with the Parquet ``file``; empty when it keeps its contract."""
    columns = list(pl.read_parquet_schema(file))
    key = one_row_per(*(name for name in KEY if name in columns)) if "id" in columns else {}
    return broken(file, applied(RULES, columns) | _intervals(columns) | key)


def _parquet(folders: Iterable[Path]) -> list[Path]:
    """The Parquet files under ``folders``, sorted."""
    return sorted(file for folder in folders for file in folder.rglob("*.parquet"))


def enforce(folders: Iterable[Path]) -> None:
    """Raise ``ContractError`` with every problem of the Parquet files under ``folders``, if any."""
    refuse(f"{file}: {problem}" for file in _parquet(folders) for problem in problems(file))
