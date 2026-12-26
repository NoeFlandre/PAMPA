"""The two labelling rounds compared: the counts of the card and of labels/agreement.json."""

import json

import polars as pl

from pampa_corpus.label.agreement import JSON_KEYS, Agreement, agreement, read

LFM = pl.DataFrame(
    {
        "id": ["a", "b", "c", "d", "e", "f"],
        "decision": ["yes", "no", "failed", "failed", "yes", "no"],
        "failure": [None, None, "truncated", None, None, None],
    }
)
GEMMA = pl.DataFrame(
    {
        "id": ["a", "b", "c", "d", "e", "f"],
        "decision": ["yes", "yes", "no", "yes", "failed", "no"],
        "failure": [None, None, None, None, "empty", None],
    }
)


def test_agreement_counts_each_round_and_the_sentences_both_decided_alike():
    result = agreement(LFM.lazy(), GEMMA.lazy())

    assert result == Agreement(
        rows=6,
        lfm_yes=2,
        gemma_yes=3,
        lfm_failed=2,
        lfm_unlabelled=1,
        gemma_failed=1,
        both_decided=3,
        agree=2,
    )
    assert result.disagree == 1


def test_json_keeps_the_keys_of_labels_agreement_json():
    data = json.loads(agreement(LFM.lazy(), GEMMA.lazy()).json())

    assert tuple(data) == JSON_KEYS
    assert data == {
        "rows": 6,
        "both_decided": 3,
        "agree": 2,
        "disagree": 1,
        "lfm_failed": 2,
        "gemma_failed": 1,
    }


def test_read_takes_each_rounds_decisions_from_its_folder(tmp_path):
    for name, table in (("labels/lfm25", LFM), ("labels/gemma4", GEMMA)):
        (tmp_path / name).mkdir(parents=True)
        table.write_parquet(tmp_path / name / "decisions.parquet")

    assert read(tmp_path, "labels/lfm25", "labels/gemma4") == agreement(LFM.lazy(), GEMMA.lazy())


def test_a_sentence_only_one_round_holds_counts_as_a_row_that_round_alone_decided():
    result = agreement(LFM.head(3).lazy(), GEMMA.tail(4).lazy())  # a to c, and c to f
    assert result == Agreement(
        rows=6,
        lfm_yes=1,
        gemma_yes=1,
        lfm_failed=1,
        lfm_unlabelled=0,
        gemma_failed=1,
        both_decided=0,
        agree=0,
    )


def test_json_is_indented_by_two_and_ends_with_a_line_break():
    text = agreement(LFM.lazy(), GEMMA.lazy()).json()
    assert text == json.dumps(json.loads(text), indent=2) + "\n"
