import hashlib
from importlib import resources

import pytest

from pampa_corpus.label import prompt

PROMPT_FILE = resources.files("pampa_corpus.label") / "prompt.txt"


def test_vendored_prompt_is_the_benchmark_prompt():
    assert hashlib.sha256(PROMPT_FILE.read_bytes()).hexdigest() == prompt.PROMPT_SHA256


def test_text_is_the_vendored_file():
    assert prompt.text() == PROMPT_FILE.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("template", "sentence", "rendered"),
    [("S: {} end", "a {} b {x}", "S: a {} b {x} end"), ("{} and {}", "x", "x and {}")],
)
def test_render_puts_the_sentence_at_the_first_placeholder(template, sentence, rendered):
    assert prompt.render(template, sentence) == rendered


def test_render_requires_the_placeholder():
    with pytest.raises(prompt.PromptError, match=r"no '\{\}' placeholder"):
        prompt.render("no slot", "x")
