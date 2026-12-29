"""The two captioners side by side: their captions of the same photos, scored on the same test regions.

Both photo pools of a map hold the same photos with the same true classes, so any difference comes from the
captions. ``results/captioners.parquet`` holds, for each map and method, both scores and their difference,
with its 95% interval.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.log import stage

from pampa_assessment.layout import KNN_DIR, LLM_PREDICTIONS, PREDICTIONS
from pampa_assessment.neighbours.knn import CARD_K
from pampa_assessment.score.held_out import ANSWER_COLUMNS
from pampa_assessment.score.paired import paired_scores

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from pampa_assessment.legend import Legend

# The first captioner's score minus the second's is the ``gap``.
CAPTIONERS = ("gemma4", "lfm3_vl")
# The published files that the comparison is made from.
INPUTS = tuple(f"*/photos/*/{path}" for path in (LLM_PREDICTIONS, f"{KNN_DIR}/{PREDICTIONS}"))


@stage("scores of the two captioners")
def captioner_scores(root: Path, legends: Mapping[str, Legend]) -> pl.DataFrame:
    """Compare the captioners on every map of ``legends``, from the photo pools under ``root``.

    One row per map (``task``), method, level and metric. The language model is scored on the photos that the
    nearest neighbours answer alone.
    """
    tables = []
    for task, legend in legends.items():
        pools = [_answers(root / task / "photos" / captioner) for captioner in CAPTIONERS]
        for method, k in (("knn", CARD_K), ("llm", None)):
            ours, theirs = (pool[method] for pool in pools)
            tables.append(
                paired_scores(ours, theirs, legend)
                .rename(dict(zip(("ours", "theirs"), CAPTIONERS, strict=True)))
                .select(
                    pl.lit(task).alias("task"),
                    pl.lit(method).alias("method"),
                    pl.lit(k, dtype=pl.Int64).alias("k"),
                    pl.all(),
                )
            )
    return pl.concat(tables)


def _answers(pool: Path) -> dict[str, pl.DataFrame]:
    """Each method's answers to the photos of the test regions."""
    knn = pl.read_parquet(pool / KNN_DIR / PREDICTIONS, columns=[*ANSWER_COLUMNS, "k"])
    held_out = knn.filter(pl.col("k") == CARD_K)
    model = pl.read_parquet(pool / LLM_PREDICTIONS, columns=ANSWER_COLUMNS)
    return {"knn": held_out, "llm": model.join(held_out, on="id", how="semi")}
