"""How close a run comes to the published one: its nearest neighbours, and the language model's answers.

The published neighbours were searched on a GPU, with vectors embedded again for that run. A run on the
processor with the vectors the corpus stores can differ from them a little: ``neighbour_gaps`` says how
often it finds the same neighbours, and ``score_gaps`` how far its scores are. ``answer_marks`` says how many
sentences the language model answers as it did. None changes a result.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
from pampa_common.marks import Mark, share

from pampa_assessment.neighbours.knn import matrix

if TYPE_CHECKING:
    from pampa_assessment.neighbours.knn import Nearest

PAIR = ["id", "neighbour"]
SCORES = ("micro_f1", "macro_f1")
SAME_CLASSES = (
    0.95  # the model always takes its likeliest word, but the batch and the GPU move the last digits
)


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


def answer_marks(sample: pl.DataFrame, ours: pl.DataFrame, published: pl.LazyFrame) -> list[Mark]:
    """How many texts of ``sample`` were answered, with the ``published`` classes and the published words."""
    columns = ["id", "predicted", "raw_output"]
    before = published.select(columns).join(sample.lazy(), on="id", how="semi").collect()
    both = ours.select(columns).join(before, on="id", suffix="_published")
    same = (both.filter(pl.col(name) == pl.col(f"{name}_published")).height for name in columns[1:])
    classes, words = (share(count, both.height) for count in same)
    return [
        Mark("texts answered", share(both.height, sample.height), 1.0),
        Mark("answers with the published classes", classes, SAME_CLASSES),
        Mark("answers with the published words", words),
    ]
