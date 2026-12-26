import pytest

from pampa_corpus.label.parse import (
    GEMMA,
    LFM,
    Answer,
    Decision,
    Failure,
    ParseMode,
    parse_answer,
    parse_generation,
)


@pytest.mark.parametrize(
    ("raw", "decision", "mode"),
    [
        ("reasoning says yes and no</think>yes", Decision.YES, ParseMode.EXACT),
        ("x</think>\n\nno", Decision.NO, ParseMode.EXACT),
        ("x</think>**Yes**.", Decision.YES, ParseMode.EXACT),
        ('x</think>"no"', Decision.NO, ParseMode.EXACT),
        ("x</think>yes, it shows fields", Decision.YES, ParseMode.LEADING),
        ("x</think>The answer is no.", Decision.NO, ParseMode.LAST),
        ("a</think>b</think>no", Decision.NO, ParseMode.EXACT),
    ],
)
def test_parses_answer_after_last_think_close(raw, decision, mode):
    verdict = parse_generation(raw, truncated=False)
    assert (verdict.decision, verdict.mode, verdict.failure) == (decision, mode, None)


@pytest.mark.parametrize(
    ("raw", "truncated", "failure"),
    [
        ("</think>yes", True, Failure.TRUNCATED),
        ("still thinking about yes", False, Failure.UNCLOSED_THINK),
        ("x</think>   ", False, Failure.EMPTY),
        ("x</think>The answer is yes or no.", False, Failure.AMBIGUOUS),
        ("x</think>oui", False, Failure.NON_ENGLISH_TOKEN),
        ("x</think>maybe", False, Failure.NO_LABEL),
        ("luf_failure:input_too_long:131072>=131072", False, Failure.INPUT_TOO_LONG),
        ("luf_failure:input_too_long:131073>131072", False, Failure.INPUT_TOO_LONG),
        ("luf_failure:input_too_long:131071>=131072", False, Failure.UNCLOSED_THINK),
        ("luf_failure:input_too_long:131073>=131072", False, Failure.INPUT_TOO_LONG),
        ("luf_failure:input_too_long:131072>131072", False, Failure.UNCLOSED_THINK),
        ("luf_failure:input_too_long:127000+4096>131072", False, Failure.INPUT_TOO_LONG),
        ("luf_failure:input_too_long:126976+4096>131072", False, Failure.UNCLOSED_THINK),
        ("luf_failure:input_too_long:127000+4096>=131072", False, Failure.UNCLOSED_THINK),
        ("luf_failure:input_too_long:131072>=131072", True, Failure.INPUT_TOO_LONG),
    ],
)
def test_failures_are_explicit(raw, truncated, failure):
    verdict = parse_generation(raw, truncated=truncated)
    assert verdict.decision is Decision.FAILED
    assert verdict.failure is failure
    assert verdict.mode is None


def test_rubric_mentions_in_reasoning_never_decide():
    assert (
        parse_generation("Answer yes for ... answer no for ...", truncated=False).decision is Decision.FAILED
    )


def test_label_inside_word_is_not_a_label():
    assert parse_answer("nobody knows").failure is Failure.NO_LABEL


@pytest.mark.parametrize(
    ("raw", "decision", "answer"),
    [
        ("<|channel>thought\nthe rubric says yes or no<channel|>no", Decision.NO, Answer.REASONED),
        ("no", Decision.NO, Answer.DIRECT),
        ("\nYes.", Decision.YES, Answer.DIRECT),
    ],
)
def test_gemma_answers_with_or_without_thinking(raw, decision, answer):
    verdict = parse_generation(raw, truncated=False, markers=GEMMA)
    assert (verdict.decision, verdict.answer, verdict.failure) == (decision, answer, None)


@pytest.mark.parametrize(
    ("raw", "failure"),
    [
        ("<|channel>thought\nstill weighing yes against no", Failure.UNCLOSED_THINK),
        ("izangizangizang", Failure.NO_LABEL),
        ("", Failure.EMPTY),
    ],
)
def test_gemma_failures(raw, failure):
    verdict = parse_generation(raw, truncated=False, markers=GEMMA)
    assert (verdict.decision, verdict.answer, verdict.failure) == (Decision.FAILED, None, failure)


def test_lfm_answers_are_always_reasoned_since_its_template_opens_the_thinking():
    assert parse_generation("x</think>yes", truncated=False).answer is Answer.REASONED
    assert parse_generation("no", truncated=False, markers=LFM).failure is Failure.UNCLOSED_THINK


def test_blank_space_before_the_opening_marker_is_still_unclosed_thinking():
    verdict = parse_generation("\n<|channel>thought\nyes", truncated=False, markers=GEMMA)
    assert (verdict.decision, verdict.failure) == (Decision.FAILED, Failure.UNCLOSED_THINK)
