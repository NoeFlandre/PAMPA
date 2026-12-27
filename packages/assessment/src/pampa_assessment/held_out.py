"""The language model scored again on the nearest neighbours' test texts.

The language model answers the whole sample; the nearest neighbours answer only
the texts of the held-out regions. To set the two side by side on the same texts,
the model's published answers are scored again on those test texts alone: micro
and macro F1 at every level with their 95% bootstrap intervals, beside a baseline
that always answers the most common true class of those texts, as the nearest
neighbours' own baseline does. Each pool folder keeps them in ``llm/held_out.parquet``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.files import save

from pampa_assessment.layout import LLM_HELD_OUT
from pampa_assessment.scoring import most_frequent_gold, score_rows

if TYPE_CHECKING:
    from pathlib import Path

    from pampa_assessment.legend import Legend

__all__ = ["LLM_HELD_OUT", "held_out_scores", "read_held_out", "write_held_out"]


def held_out_scores(model: pl.DataFrame, knn: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Score the model's answers (``model``) on the texts the neighbours answer (``knn``)."""
    rows = model.filter(pl.col("id").is_in(knn["id"].unique().implode()))
    baseline, _ = most_frequent_gold(rows)
    return pl.DataFrame(score_rows(rows, legend, baseline))


def write_held_out(folder: Path, scores: pl.DataFrame) -> Path:
    """Write the scores under ``folder``; return their path."""
    path = folder / LLM_HELD_OUT
    path.parent.mkdir(parents=True, exist_ok=True)
    save(path, scores.write_parquet)
    return path


def read_held_out(folder: Path) -> pl.DataFrame | None:
    """Read the scores of a folder, or ``None`` when it has none."""
    path = folder / LLM_HELD_OUT
    return pl.read_parquet(path) if path.exists() else None


# The columns of an answer table that scoring reads.
ANSWER_COLUMNS = ["id", "gold_identifiers", "predicted"]


def read_answers(predictions: Path, knn: Path) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """Read the answers to slice: the model's, and the neighbours' if they exist."""
    model = pl.read_parquet(predictions, columns=ANSWER_COLUMNS)
    if not knn.exists():
        return model, None
    return model, pl.read_parquet(knn, columns=[*ANSWER_COLUMNS, "k"])
