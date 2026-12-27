"""The best pool of each eval, and the findings and sizes the root card quotes, drawn from the scores."""

from __future__ import annotations

import polars as pl
from pampa_common.rows import rows

from pampa_assessment import settings
from pampa_assessment.neighbours.knn import CARD_K, KnnRow
from pampa_assessment.neighbours.location import GapRow
from pampa_assessment.publish.card import (
    EVALS,
)
from pampa_assessment.publish.comparison.pools import (
    Variant,
    by_landuse,
    compared_row,
    corpus_members,
    level_one_row,
    originals,
    paired_row,
    rows_at_k,
)


def best_pools(pools: list[Variant]) -> list[tuple[str, Variant]]:
    """Return each eval's heading and its pool with the best model micro F1, L1.

    The matched English pools are controls for the translated runs, not part of
    the corpus: they are left out here and shown with the translated runs only.
    """
    best = []
    for task, unit, heading in EVALS:
        members = corpus_members(pools, task, unit)
        if members:
            top = max(members, key=lambda pool: level_one_row(pool)["micro_f1"])
            best.append((heading, top))
    return best


def knn_level_one(pool: Variant) -> KnnRow | None:
    """Return the neighbours' level-1 row at ``CARD_K``, or None without them."""
    if pool.knn is None:
        return None
    at_k = rows_at_k(pool.knn.metrics, CARD_K)
    return rows(at_k.filter(pl.col("level") == 1), KnnRow)[0]


def location_row(pool: Variant, metric: str) -> GapRow | None:
    """Return the pool's level-1 text-against-location row for ``metric``, or None without it."""
    if pool.location is None:
        return None
    gaps = pool.location.filter((pl.col("level") == 1) & (pl.col("metric") == metric))
    return next(iter(rows(gaps, GapRow)), None)


def text_takeaways(pools: list[Variant]) -> str:
    """Return what the land-use label and machine translation change, each computed from the scores."""
    lines = [_label_takeaway(pools), _translation_takeaway(pools)]
    return "\n".join(f"- {line}" for line in lines if line)


def sample_sizes(pools: list[Variant]) -> str:
    """Return how many texts each group of the texts chart is scored on, as ``57,477 to 100,000 texts``."""
    counts = sorted({paired_row(pool)["sentences"] for pool in pools if pool.unit == "sentence"})
    if not counts:
        return ""
    sizes = f"{counts[0]:,}" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,}"
    return f"{sizes} texts per group"


def held_out_texts(pools: list[Variant]) -> str:
    """Return the range of held-out texts the card's comparison scores per eval, or nothing."""
    counts = [compared_row(pool)["sentences"] for _, pool in best_pools(pools) if pool.held_out is not None]
    return f"{min(counts):,} to {max(counts):,} texts per eval" if counts else ""


def _label_gaps(pools: list[Variant]) -> list[float]:
    """Return yes minus no model micro F1 at level 1, per eval and labeller."""
    pairs = [
        by_landuse(originals(pools, task, unit), labelling_round)
        for task, unit, _ in EVALS
        for labelling_round in settings.LABELLER_NAMES
    ]
    return [
        paired_row(pair["yes"])["micro_f1"] - paired_row(pair["no"])["micro_f1"]
        for pair in pairs
        if {"yes", "no"} <= pair.keys()
    ]


def _label_takeaway(pools: list[Variant]) -> str:
    gaps = _label_gaps(pools)
    if not gaps:
        return ""
    claim = "say more about the land" if min(gaps) > 0 else "against the others"
    return (
        f"**Sentences labelled as describing land use {claim}**: "
        f"micro F1 {min(gaps):+.3f} to {max(gaps):+.3f} against the other "
        "sentences, per eval and labeller."
    )


def _translation_gaps(pools: list[Variant]) -> list[float]:
    """Return translated minus matched English model micro F1, per eval and round."""
    translated, matched = _by_eval(pools, "translated"), _by_eval(pools, "matched")
    return [
        paired_row(run)["micro_f1"] - paired_row(matched[key])["micro_f1"]
        for key, run in translated.items()
        if key in matched
    ]


def _by_eval(pools: list[Variant], sentences: str) -> dict[tuple[str, str], Variant]:
    """Return the pools of one kind of sentences, by task and labelling round."""
    return {(pool.task, pool.labelling_round): pool for pool in pools if pool.sentences == sentences}


def _translation_takeaway(pools: list[Variant]) -> str:
    gaps = _translation_gaps(pools)
    if not gaps:
        return ""
    return (
        "**Non-English sentences, machine-translated**, against English sentences of the same "
        f"cells: micro F1 {min(gaps):+.3f} to {max(gaps):+.3f}."
    )
