"""Tests of build.py: escaping, prompt layout and the figure, without the Hub."""

from build import CAPTIONERS, HERE, PROMPT, SOURCE, appendix, escape, prompt_body


def test_escape_specials() -> None:
    """LaTeX specials of the prompt are escaped."""
    assert escape("a & b_c 50% <2m >5m") == r"a \& b\_c 50\% \textless{}2m \textgreater{}5m"


def test_escape_quotes_pair_up() -> None:
    """Straight double quotes open and close in turn."""
    assert escape('such as "a:" or "b:"') == "such as ``a:'' or ``b:''"


def test_prompt_blocks_and_lines() -> None:
    """Blank lines separate blocks, other lines break inside a block."""
    assert prompt_body("one\ntwo\n\nthree\n") == "one\\\\\ntwo\n\n\\smallskip\nthree"


def test_appendix_quotes_the_dataset_prompt() -> None:
    """The fragment holds both labels, the dataset prompt and three boxes."""
    text = appendix(PROMPT.read_text(encoding="utf-8"), {"gemma4": "G & g", "lfm3_vl": "L"})
    assert r"\label{app:caption-prompt}" in text
    assert r"\label{fig:caption-example}" in text
    assert r"11. human\_evidence \& activities" in text
    assert r"G \& g" in text
    assert text.count(r"\begin{promptbox}") == len(CAPTIONERS) + 1


def test_the_committed_appendix_is_up_to_date() -> None:
    """It quotes today's prompt and the captions of the current release. If not, run build.py again."""
    text = (HERE / "appendix.tex").read_text(encoding="utf-8")
    assert text.startswith(f"{SOURCE}\n")
    assert prompt_body(PROMPT.read_text(encoding="utf-8")) in text
