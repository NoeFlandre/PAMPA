import pytest

from pampa_assessment.answer.pipeline import (
    RESULT_SCHEMA,
    Generation,
    build_prompts,
    build_rows,
    interpret,
)
from pampa_assessment.answer.prompt import PROMPT_VERSION, build_messages, candidates
from pampa_assessment.legend import Legend
from support import CONFIG, make_order


def test_interpret_treats_truncation_as_an_error(legend: Legend) -> None:
    valid = frozenset(c.identifier for c in candidates(legend))
    truncated = interpret(Generation("FINAL: MA211", "length"), valid)
    assert truncated.identifiers == ()
    assert truncated.error == "truncated"


def test_interpret_parses_a_complete_answer(legend: Legend) -> None:
    valid = frozenset(c.identifier for c in candidates(legend))
    answer = interpret(Generation("FINAL: MA211", "stop"), valid)
    assert answer.identifiers == ("MA211",)


def test_build_prompts_keeps_the_sentence_order(legend: Legend) -> None:
    prompts = build_prompts(make_order(2), legend)
    assert [prompt[1]["content"].endswith(f"sentence {i}") for i, prompt in enumerate(prompts)] == [
        True,
        True,
    ]


def test_build_rows_records_gold_prediction_and_run_metadata(legend: Legend) -> None:
    rows = build_rows(
        make_order(1),
        [Generation("FINAL: MA211, NOWHERE", "stop")],
        legend,
        CONFIG,
        created_at="2026-01-01T00:00:00+00:00",
    )
    assert rows.schema == RESULT_SCHEMA
    assert rows.row(0, named=True) == {
        "id": "s0",
        "text": "sentence 0",
        "region": "r",
        "polygon_id": "way/0",
        "cell": "851fb467fffffff",
        "lat": 45.0,
        "lon": 5.0,
        "round": 0,
        "position": 0,
        "gold_codes": [1101],
        "gold_identifiers": ["MA211"],
        "raw_output": "FINAL: MA211, NOWHERE",
        "finish_reason": "stop",
        "predicted": ["MA211"],
        "invalid": ["NOWHERE"],
        "parse_error": "",
        "prompt_version": PROMPT_VERSION,
        "model": "model",
        "model_revision": "rev",
        "source_revision": "data",
        "seed": 1,
        "engine": "fake",
        "gpu": "A100",
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def test_build_rows_needs_one_answer_per_sentence(legend: Legend) -> None:
    with pytest.raises(ValueError, match="shorter"):
        build_rows(make_order(2), [Generation("FINAL: MA211", "stop")], legend, CONFIG, created_at="t")


def test_build_prompts_asks_the_question_of_the_task(legend: Legend) -> None:
    (prompt,) = build_prompts(make_order(1), legend, "worldcover")
    assert prompt == build_messages("sentence 0", legend, "worldcover")
    assert prompt != build_messages("sentence 0", legend)


def test_build_rows_stores_parse_errors(legend: Legend) -> None:
    rows = build_rows(
        make_order(1),
        [Generation("no answer", "stop")],
        legend,
        CONFIG,
        created_at="t",
    )
    assert rows["parse_error"].to_list() == ["no_final_line"]
