"""The two labelling rounds compared: the counts of the card and of labels/agreement.json."""

import json

import polars as pl

from pampa_corpus.label.agreement import JSON_KEYS, Agreement, agreement

ROWS = pl.LazyFrame(
    {
        "label_lfm25": ["yes", "no", "failed", "failed", "yes", "no"],
        "label_gemma4": ["yes", "yes", "no", "yes", "failed", "no"],
    }
)


def test_agreement_counts_each_round_and_the_sentences_both_decided_alike():
    result = agreement(ROWS)

    assert result == Agreement(
        rows=6,
        lfm_yes=2,
        gemma_yes=3,
        lfm_failed=2,
        gemma_failed=1,
        both_decided=3,
        agree=2,
    )
    assert result.disagree == 1


def test_json_keeps_the_keys_of_labels_agreement_json():
    data = json.loads(agreement(ROWS).json())

    assert tuple(data) == JSON_KEYS
    assert data == {
        "rows": 6,
        "both_decided": 3,
        "agree": 2,
        "disagree": 1,
        "lfm_failed": 2,
        "gemma_failed": 1,
    }


def test_a_sentence_not_labelled_yet_counts_as_a_row_and_nothing_else():
    rows = pl.LazyFrame({"label_lfm25": ["yes", None, None], "label_gemma4": [None, "failed", None]})
    assert agreement(rows) == Agreement(
        rows=3, lfm_yes=1, gemma_yes=0, lfm_failed=0, gemma_failed=1, both_decided=0, agree=0
    )


def test_json_is_indented_by_two_and_ends_with_a_line_break():
    text = agreement(ROWS).json()
    assert text == json.dumps(json.loads(text), indent=2) + "\n"
