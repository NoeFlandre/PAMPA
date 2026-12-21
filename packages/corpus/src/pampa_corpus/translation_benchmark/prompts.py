"""The prompt of each model, as token ids for vLLM, and the token budget of its translation.

Each template follows the model's card where it gives a translation prompt, else a plain instruction through
the model's own chat template (``generic_chat``):

* ``translategemma``: the model's chat template, given the ISO 639-1 codes it names languages by. A language
  without one (``ckb_Arab``) gets the plain instruction, written in the template's turn format.
* ``plamo3_translate``: the PFML3 format of the PLaMo 3 Translate card, with the tokenizer's BOS.
* ``hy_mt2`` and ``hy_mt15``: the instructions of the Hy-MT2 and HY-MT1.5 cards.
* ``qwen_nothink``: the plain instruction with ``enable_thinking=False``: without it, Qwen writes its
  reasoning into the output and runs out of tokens.

NLLB takes no prompt: ``generate`` gives it the source with its language code. ``PROMPT_VERSION`` is stored
with each translation: 5 for these templates, 6 for NLLB's source codes as the corpus maps them (#464).
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from pampa_common.digest import sha256_text

from pampa_corpus.translate import checks

PROMPT_VERSION, NLLB_PROMPT_VERSION = "5", "6"
GENERIC = "Translate the following text into English. Output only the translation.\n\n"
HY_MT2 = (
    "Translate the following text into English. Note that you should only output the translated "
    "result without any additional explanation:\n\n"
)
HY_MT15 = "Translate the following segment into English, without additional explanation.\n\n"
PLAMO = (
    "<|plamo:tag|>dataset<|plamo:msg|>translation"
    "<|plamo:tag|>input<|plamo:msg|>{text}"
    "<|plamo:tag|>output<|plamo:key|>lang<|plamo:val|>en<|plamo:msg|>"
)
PLAMO_STOP = ("<|plamo:tag|>", "<|plamo:bos|>")
TRANSLATEGEMMA_TURN = "<bos><start_of_turn>user\n{turn}<end_of_turn>\n<start_of_turn>model\n"
THINKING_ENDS = ("<channel|>", "</think>")  # reasoning some chat models write even with thinking off


class Tokenizer(Protocol):
    """The model's tokenizer, as vLLM loads it."""

    def apply_chat_template(self, conversation: list[dict[str, Any]], **options: Any) -> str:
        """The conversation as the model's prompt text."""
        ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        """Token ids of ``text``."""
        ...


@dataclass(frozen=True)
class Prompt:
    """One prompt: its text, whether the tokenizer adds its special tokens, and the strings that end it."""

    text: str
    special_tokens: bool = False
    stop: tuple[str, ...] = ()

    @property
    def sha256(self) -> str:
        """The prompt text's hash, stored with the translation."""
        return sha256_text(self.text)


def _chat(tokenizer: Tokenizer, content: str | list[dict[str, str]], **options: bool) -> Prompt:
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True, **options
    )
    return Prompt(str(text))


def _translategemma(tokenizer: Tokenizer, source: str, code: str | None) -> Prompt:
    if not code:
        return Prompt(TRANSLATEGEMMA_TURN.format(turn=GENERIC + source))
    content = [{"type": "text", "source_lang_code": code, "target_lang_code": "en", "text": source}]
    return _chat(tokenizer, content)


TEMPLATES: dict[str, Callable[[Tokenizer, str, str | None], Prompt]] = {
    "generic_chat": lambda tokenizer, source, _: _chat(tokenizer, GENERIC + source),
    "qwen_nothink": lambda tokenizer, source, _: _chat(tokenizer, GENERIC + source, enable_thinking=False),
    "hy_mt2": lambda tokenizer, source, _: _chat(tokenizer, HY_MT2 + source),
    "hy_mt15": lambda tokenizer, source, _: _chat(tokenizer, HY_MT15 + source),
    "translategemma": _translategemma,
    "plamo3_translate": lambda _, source, __: Prompt(PLAMO.format(text=source), True, PLAMO_STOP),
}


def prompt(template: str, tokenizer: Tokenizer, source: str, code: str | None) -> Prompt:
    """The prompt of ``template`` for ``source``, with ``code`` the language's prompt code, if any."""
    if template not in TEMPLATES:
        raise ValueError(f"no prompt template {template!r}")
    return TEMPLATES[template](tokenizer, source, code)


def budget(tokenizer: Tokenizer, source: str) -> int:
    """Tokens the translation may generate, from the source's own tokens (as the corpus counts them)."""
    return checks.budget(len(tokenizer.encode(source, add_special_tokens=False)))


def clean(output: str) -> str:
    """The translation without any reasoning written before it."""
    for end in THINKING_ENDS:
        output = output.rpartition(end)[2] if end in output else output
    return output.strip()
