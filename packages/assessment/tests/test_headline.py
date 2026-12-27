"""The root card's findings, each computed from the scores."""

from dataclasses import replace

import polars as pl

from pampa_assessment.comparison import Variant
from pampa_assessment.comparison.headline import (
    best_pools,
    held_out_texts,
    location_row,
    sample_sizes,
    text_takeaways,
)
from pampa_assessment.legend import Legend
from support import gap_table, make_variant


def paired(legend: Legend, micro_f1: float, **fields: str) -> Variant:
    """Return a pool whose scores against its paired group have this micro F1."""
    pool = make_variant(legend, fields.pop("landuse", "yes"), 10)
    return replace(pool, balanced=pl.DataFrame({"micro_f1": [micro_f1]}), **fields)


def test_text_takeaways_give_one_bullet_per_finding(legend: Legend) -> None:
    pools = [
        paired(legend, 0.7),
        paired(legend, 0.2, landuse="no"),
        paired(legend, 0.3, sentences="translated"),
        paired(legend, 0.5, sentences="matched"),
    ]

    assert text_takeaways(pools) == (
        "- **Sentences labelled as describing land use say more about the land**: micro F1 +0.500 to "
        "+0.500 against the other sentences, per eval and labeller.\n"
        "- **Non-English sentences, machine-translated**, against English sentences of the same cells: "
        "micro F1 -0.200 to -0.200."
    )


def test_without_pairs_there_are_no_text_takeaways() -> None:
    assert not text_takeaways([])


def test_a_pool_without_the_metric_has_no_location_row(legend: Legend) -> None:
    gaps = gap_table((0.1, 0.06), (0.01, 0.02)).filter(pl.col("metric") == "micro_f1")
    pool = replace(make_variant(legend, "yes", 10), location=gaps)

    assert location_row(pool, "macro_f1") is None


def test_the_best_pools_leave_out_the_matched_control_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    matched = replace(
        make_variant(legend, "yes", 10, labelling_round="gemma4-e4b-p2fb4856"),
        sentences="matched",
        metrics=yes.metrics.with_columns(micro_f1=pl.lit(0.9)),
    )

    assert best_pools([yes, matched]) == [("EUNIS habitats, corpus sentences", yes)]


def test_the_sizes_are_those_of_the_texts_scored(legend: Legend) -> None:
    counts = [pl.DataFrame({"level": [1], "sentences": [texts]}) for texts in (1_700, 1_900)]
    small, large = (
        replace(make_variant(legend, "yes", 10), task=task, held_out=count, balanced=count)
        for task, count in zip(("eunis", "worldcover"), counts, strict=True)
    )

    assert held_out_texts([large, small]) == "1,700 to 1,900 texts per eval"
    assert sample_sizes([large, small]) == "1,700 to 1,900 texts per group"
    assert sample_sizes([small]) == "1,700 texts per group"


def test_without_scores_there_are_no_sizes(legend: Legend) -> None:
    photos = replace(make_variant(legend, "photos", 10), unit="photo", captioner="gemma4")

    assert (held_out_texts([photos]), sample_sizes([photos])) == ("", "")
