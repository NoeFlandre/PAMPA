"""chrF++, the language of each translation and the failure checks, the columns every score row carries.

COMET-22 and MetricX-24 come from ``scripts/translation_metrics.py``, in their own environment. A score row is
a segment, its translation (``generate``), those two neural scores, and the columns added here:

* ``chrf_pp``: chrF++ of the sentence (sacrebleu, character 6-grams and word 2-grams), 0 to 100.
* ``detected_lang``: GlotLID v3's language for the translation.
* ``truncated``: the translation stopped at its token budget, not at its end.
* ``empty``, ``repetition_loop``, ``length_ratio_outlier``, ``untranslated_copy``, ``wrong_language``: the
  corpus's own failure checks (``translate.checks``), so the benchmark and the corpus flag alike.
"""

from collections.abc import Callable
from functools import cache
from typing import TYPE_CHECKING

import polars as pl

from pampa_corpus.translate import checks

if TYPE_CHECKING:
    from sacrebleu.metrics import CHRF

FLAGS = ("empty", "repetition_loop", "length_ratio_outlier", "untranslated_copy", "wrong_language")


@cache
def _chrf_pp() -> "CHRF":
    """The chrF++ scorer. sacrebleu loads only to score, not to read results."""
    from sacrebleu.metrics import CHRF

    return CHRF(word_order=2)


def chrf(hypothesis: str, reference: str) -> float:
    """chrF++ of one sentence."""
    return float(_chrf_pp().sentence_score(hypothesis, [reference]).score)


def check(rows: pl.DataFrame, identify: Callable[[list[str]], list[str]]) -> pl.DataFrame:
    """``rows`` with chrF++, the detected language, ``truncated`` and the failure checks."""
    hypotheses = rows["hypothesis"].to_list()
    detected = identify(hypotheses)
    failed = [
        set(checks.failed(source, hypothesis, language))
        for source, hypothesis, language in zip(rows["source"], hypotheses, detected, strict=True)
    ]
    return rows.with_columns(
        truncated=pl.col("finish_reason") == "length",
        chrf_pp=pl.Series([chrf(h, r) for h, r in zip(hypotheses, rows["reference"], strict=True)]),
        detected_lang=pl.Series(detected, dtype=pl.String),
        **{flag: pl.Series([flag in names for names in failed], dtype=pl.Boolean) for flag in FLAGS},
    )
