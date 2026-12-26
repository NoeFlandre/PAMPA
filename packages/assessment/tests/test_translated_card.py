"""The root card's section on translated sentences and its splice into the card."""

from dataclasses import replace

import polars as pl
import pytest
from pampa_common.skeleton import missing_legends

from pampa_assessment import settings
from pampa_assessment.comparison import Variant, splice_section
from pampa_assessment.legend import Legend
from pampa_assessment.scoring import score_prefixes, summarize
from pampa_assessment.translated_card import (
    _takeaway,
    language_table,
    splice,
    translation_section,
)
from support import knn_results, make_results, place_results

GEMMA = "gemma4-e4b-p2fb4856"


def make_run(legend: Legend, sentences: str, folder: str, labelling_round: str = GEMMA) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse="yes",
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=10,
        knn=knn_results(),
        places=place_results(),
        labelling_round=labelling_round,
        folder=f"{folder}/" if folder else "",
        sentences=sentences,
    )


@pytest.fixture
def runs(legend: Legend) -> list[Variant]:
    return [
        make_run(legend, "translated", "eunis/sentences/translated/gemma4"),
        make_run(legend, "matched", "eunis/sentences/matched/gemma4"),
        make_run(legend, "original", ""),
    ]


LANGUAGES = {
    "eunis/sentences/translated/gemma4": pl.DataFrame(
        {
            "language": ["deu_Latn", "deu_Latn", "fra_Latn"],
            "level": [1, 2, 1],
            "sentences": [1200, 1200, 30],
            "micro_f1": [0.5, 0.4, 0.25],
            "macro_f1": [0.2, 0.1, 0.125],
        }
    )
}


def test_section_compares_translated_matched_and_english_runs(
    runs: list[Variant],
) -> None:
    text = translation_section(runs, LANGUAGES)
    assert text.startswith("## Translated sentences\n")
    assert missing_legends(text) == []
    assert "### EUNIS habitats" in text
    assert "### WorldCover" not in text
    assert "Gemma 4 E4B-it, describes land use, translated |" in text
    assert "Gemma 4 E4B-it, describes land use, English in the translated cells |" in text
    assert "In short:** In the Gemma 4 E4B-it pool, translated sentences" in text
    assert "| `deu_Latn` | 0.500 / 0.200 (1,200 sentences) |" in text
    assert "| `fra_Latn` | 0.250 / 0.125 (30 sentences) |" in text


def test_language_table_marks_a_language_one_run_lacks(legend: Legend) -> None:
    lfm = make_run(legend, "translated", "eunis/sentences/translated/lfm25", settings.DEFAULT_ROUND)
    matched = make_run(legend, "matched", "eunis/sentences/matched/lfm25", settings.DEFAULT_ROUND)
    gemma = make_run(legend, "translated", "eunis/sentences/translated/gemma4")
    gemma_matched = make_run(legend, "matched", "eunis/sentences/matched/gemma4")
    languages = {
        **LANGUAGES,
        "eunis/sentences/translated/lfm25": LANGUAGES["eunis/sentences/translated/gemma4"].head(1),
    }
    text = translation_section([lfm, matched, gemma, gemma_matched], languages)
    assert "| Language | LFM2.5-2.6B | Gemma 4 E4B-it |" in text
    assert "| `fra_Latn` | n/a | 0.250 / 0.125 (30 sentences) |" in text
    assert "| `deu_Latn` | 0.500 / 0.200 (1,200 sentences) |" in text


CARD = """---
license: other
configs:
- config_name: a-predictions
  data_files: a/predictions.parquet
  default: true
- config_name: eunis-sentences-yes-lfm-predictions
  data_files: eunis/sentences/yes/lfm25/llm/predictions.parquet
- config_name: eunis-sentences-translated-gemma-predictions
  data_files: eunis/sentences/translated/gemma4/llm/predictions.parquet
tags:
- x
---

# Card

## Results

Scores.

## Limitations

Maps.
"""


def test_splice_adds_the_section_keeps_the_configs_and_is_idempotent() -> None:
    section = "## Translated sentences\n\nNew.\n\n"
    once = splice(CARD, section)
    assert once.split("\n---\n", 1)[0] == CARD.split("\n---\n", 1)[0]
    assert "Scores.\n\n## Translated sentences\n\nNew.\n\n## Limitations\n" in once
    assert splice(once, section) == once


def test_splice_section_needs_a_limitations_section() -> None:
    with pytest.raises(ValueError, match="Limitations"):
        splice_section("# Card\n", "## Translated sentences\n\nNew.\n\n")


def test_section_without_language_scores_has_no_language_table(
    runs: list[Variant],
) -> None:
    text = translation_section(runs, {})
    assert "per source language" not in text


def test_the_takeaway_sets_each_translated_run_against_the_english_of_its_own_labeller(
    legend: Legend,
) -> None:
    def scored_run(sentences: str, labelling_round: str, score: float) -> Variant:
        run = make_run(legend, sentences, f"eunis/sentences/{sentences}/x", labelling_round)
        # Another sample size and another level, which the sentence must not read.
        rows = [(1, 1, 0.9), (3, 2, 0.8), (3, 1, score)]
        metrics = pl.DataFrame(rows, schema=["prefix", "level", "micro_f1"], orient="row")
        return replace(run, metrics=metrics.with_columns(macro_f1="micro_f1"))

    runs = [
        scored_run("translated", settings.DEFAULT_ROUND, 0.11),
        scored_run("translated", GEMMA, 0.12),
        scored_run("matched", GEMMA, 0.13),
        scored_run("matched", settings.DEFAULT_ROUND, 0.14),
    ]
    assert _takeaway(runs) == (
        "In the LFM2.5-2.6B pool, translated sentences reach micro F1 0.110 at level 1, "
        "English sentences of the same cells 0.140; "
        "in the Gemma 4 E4B-it pool, translated sentences reach micro F1 0.120 at level 1, "
        "English sentences of the same cells 0.130."
    )


def test_the_language_table_has_its_intro_and_ends_the_section(runs: list[Variant]) -> None:
    text = translation_section(runs, LANGUAGES)
    assert (
        ".\n\nLanguage model, micro / macro F1 at level 1, per source language "
        "(the most common ones; all in each folder's `llm/languages.parquet`):\n\n| Language |"
    ) in text
    assert "### EUNIS habitats\n\n" in text
    assert text.endswith("*\n\n")
    assert "XX" not in text


def test_languages_keep_the_order_of_the_first_run(legend: Legend) -> None:
    run = make_run(legend, "translated", "eunis/sentences/translated/gemma4")
    names = ["zul", "fra", "abk", "deu", "ita"]
    scores = pl.DataFrame(
        {
            "language": names,
            "level": [1] * 5,
            "sentences": [1] * 5,
            "micro_f1": [0.5] * 5,
            "macro_f1": [0.5] * 5,
        }
    )
    rows = language_table([(run, scores)]).splitlines()[2:]
    assert [row.split("`")[1] for row in rows] == names


def test_a_rule_in_the_text_does_not_end_the_front_matter() -> None:
    card = CARD.replace("Scores.", "Scores.\n\n---\n\nMore.")
    section = "## Translated sentences\n\nNew.\n\n"
    assert splice(card, section) == card.replace("## Limitations", f"{section}## Limitations")
