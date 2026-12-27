import pytest

from pampa_corpus.label.records import (
    MAX_RECORDED_TOKEN_COUNT,
    RULE_NO_LETTERS,
    Answer,
    Generation,
    from_sglang,
    input_too_long_failure,
    rule_decided_no,
)


def test_from_sglang_reads_every_field():
    output: Answer = {
        "text": "yes",
        "meta_info": {
            "finish_reason": {"type": "length"},
            "completion_tokens": 7,
            "spec_verify_ct": 3,
            "spec_num_correct_drafts": 5,
            "spec_num_proposed_drafts": 9,
            "e2e_latency": 2,
        },
    }
    assert from_sglang("sha", output, 11) == Generation(
        text_sha256="sha",
        raw_output="yes",
        prompt_tokens=11,
        generated_tokens=7,
        finish_reason="length",
        truncated=True,
        verify_steps=3,
        accepted_drafts=5,
        proposed_drafts=9,
        latency_s=2.0,
    )
    assert isinstance(from_sglang("sha", output, 11).latency_s, float)


def test_from_sglang_defaults_for_missing_fields():
    assert from_sglang("sha", {}, 4) == Generation("sha", "", 4, 0, "unknown", False, None, None, None, None)


def test_from_sglang_finish_reason_variants():
    def kind(finish):
        return from_sglang("s", {"meta_info": {"finish_reason": finish}}, 0).finish_reason

    assert kind("stop") == "stop"
    assert kind({"type": "stop"}) == "stop"
    assert kind({}) == "unknown"
    assert kind(None) == "unknown"
    assert from_sglang("s", {"meta_info": {"finish_reason": "stop"}}, 0).truncated is False


def test_from_sglang_zero_latency_is_kept_and_zero_steps_dropped():
    g = from_sglang("s", {"meta_info": {"e2e_latency": 0, "spec_verify_ct": 0}}, 0)
    assert g.latency_s == 0.0
    assert g.verify_steps is None


def test_rule_decided_no_parses_as_a_plain_no():
    row = rule_decided_no("sha", 9)
    assert row == Generation("sha", "</think>no", 9, 0, RULE_NO_LETTERS, False, None, None, None, None)


@pytest.mark.parametrize(
    ("limits", "overflow"),
    [
        ((1, 1), "1>=1"),
        ((330_533, 131_072), "330533>131072"),
        ((131_072, 131_072), "131072>=131072"),
        (
            (MAX_RECORDED_TOKEN_COUNT, MAX_RECORDED_TOKEN_COUNT),
            f"{MAX_RECORDED_TOKEN_COUNT}>={MAX_RECORDED_TOKEN_COUNT}",
        ),
        # The prompt fits, but not with the tokens of the answer.
        ((127_000, 131_072, 4_096), "127000+4096>131072"),
        (
            (MAX_RECORDED_TOKEN_COUNT - 2, MAX_RECORDED_TOKEN_COUNT - 1, 2),
            f"{MAX_RECORDED_TOKEN_COUNT - 2}+2>{MAX_RECORDED_TOKEN_COUNT - 1}",
        ),
    ],
)
def test_input_too_long_failure_records_the_overflow_without_truncating(limits, overflow):
    raw = f"luf_failure:input_too_long:{overflow}"
    assert input_too_long_failure("sha", *limits) == Generation(
        "sha", raw, limits[0], 0, "input_too_long", False, None, None, None, None
    )
