import pytest

from pampa_assessment.answer.parsing import parse_prediction

VALID = frozenset({"MA211", "MA22", "URBAN"})
NO_LINE = "no_final_line"


@pytest.mark.parametrize(
    ("text", "identifiers", "invalid", "error"),
    [
        ("The saltmarsh is clear.\nFINAL: MA211, MA22", ("MA211", "MA22"), (), None),
        # The last line counts, wherever it starts.
        ("FINAL: URBAN\nOn reflection:\nFINAL: MA22", ("MA22",), (), None),
        ("Draft FINAL: URBAN\nSo the answer is FINAL: none", (), (), None),
        ("I think it is MA211.", (), (), NO_LINE),
        # Each identifier once, in order. An unknown one is kept apart.
        ("FINAL: MA22, forest, MA22, URBAN, , MA999", ("MA22", "URBAN"), ("forest", "MA999"), None),
        ("No habitat.\nFINAL: none", (), (), None),
        ("FINAL:", (), (), None),
        # Emphasis, quotes and brackets are not part of an answer.
        ("**FINAL:** `MA211`.", ("MA211",), (), None),
        ("FINAL: None", (), (), None),
        ("FINAL: [none]", (), (), None),
        ("FINAL: `NONE`", (), (), None),
        ("FINAL: `MA211`, `forest`, `MA22`", ("MA211", "MA22"), ("forest",), None),
        # Only the text after the last end of thinking is the answer.
        ("FINAL: URBAN, MA22\nWait. Thus FINAL: none.</think>FINAL: MA211", ("MA211",), (), None),
        ("FINAL: URBAN</think>I cannot tell.", (), (), NO_LINE),
        ("FINAL: URBAN</think>\nFINAL: MA22\n</think>I cannot tell.", (), (), NO_LINE),
    ],
)
def test_an_answer_is_read_from_its_last_final_line(
    text: str, identifiers: tuple[str, ...], invalid: tuple[str, ...], error: str | None
) -> None:
    prediction = parse_prediction(text, VALID)
    assert (prediction.identifiers, prediction.invalid, prediction.error) == (identifiers, invalid, error)
