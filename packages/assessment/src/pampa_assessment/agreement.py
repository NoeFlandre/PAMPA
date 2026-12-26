"""How close a nearest-neighbour run comes to the published one.

The published neighbours were searched on a GPU, with vectors embedded again for that run. A run on the
processor with the vectors the corpus stores can differ from them a little: ``neighbour_gaps`` says how
often it finds the same neighbours, and ``score_gaps`` how far its scores are. Neither changes a result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from pampa_assessment.knn import matrix

if TYPE_CHECKING:
    from pampa_assessment.knn import Nearest

PAIR = ["id", "neighbour"]
SCORES = ("micro_f1", "macro_f1")


def neighbour_gaps(
    train: pl.DataFrame, test: pl.DataFrame, published: pl.DataFrame, nearest: Nearest
) -> dict[str, float]:
    """Search ``train`` for each text of ``test`` and compare with the ``published`` neighbours.

    Both tables hold ``id`` and ``vector``. They may hold only a part of the run's texts. Then only the
    published neighbours in ``train`` count, and a test text with m of them is compared on its m nearest.
    """
    listed = (
        published.select("id", pl.col("neighbours").alias("neighbour"), "similarities")
        .explode("neighbour", "similarities")
        .filter(pl.col("id").is_in(test["id"].implode()), pl.col("neighbour").is_in(train["id"].implode()))
    )
    counts = listed.group_by("id").len("count")
    asked = test.join(counts, on="id")
    found, similarities = nearest(matrix(asked), matrix(train), int(counts["count"].to_numpy().max()))
    rows = pl.DataFrame(
        {"id": asked["id"], "count": asked["count"], "row": found, "similarity": similarities}
    )
    ours = (
        rows.explode("row", "similarity")
        .filter(pl.int_range(pl.len()).over("id") < pl.col("count"))
        .with_columns(neighbour=pl.col("row").replace_strict(range(train.height), train["id"]))
    )
    shared = ours.join(listed, on=PAIR)
    gap = (shared["similarity"] - shared["similarities"]).abs().to_numpy()
    return {
        "test_texts": asked.height,
        "neighbours": listed.height,
        "found_again": shared.height / listed.height,
        "similarity_gap_mean": float(gap.mean()),
        "similarity_gap_max": float(gap.max()),
    }


def score_gaps(ours: pl.DataFrame, published: pl.DataFrame) -> pl.DataFrame:
    """Return the scores of a run minus the published ones, per k and level."""
    keys = ["k", "level"]
    both = ours.join(published, on=keys, suffix="_published").sort(keys)
    return both.select(*keys, *(pl.col(name) - pl.col(f"{name}_published") for name in SCORES))
