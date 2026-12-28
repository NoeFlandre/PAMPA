"""The generation budget and failure checks of the benchmark that chose NLLB.

Taken from ``llms-xx-to-en-translation`` at ``d045886`` (``xx_to_en.lengths``, ``xx_to_en.failures``), with
its defaults fixed and its behaviour unchanged, so that the translations stay comparable with the benchmark.
"""

import re
import unicodedata

ENGLISH = "eng_Latn"
_WORD = re.compile(r"\w+")
_LOOP_PERIODS = range(1, 6)  # a run of 1 to 5 words ...
_LOOP_REPEATS = 4  # ... repeated 4 times in a row
_RATIO = (0.33, 3.0)  # the output's words over the source's, outside this range: an outlier


def budget(source_tokens: int) -> int:
    """Tokens a translation may generate: 3x its source's, clamped to [32, 2048]."""
    return min(2048, max(32, 3 * source_tokens))


def failed(source: str, output: str, language: str) -> list[str]:
    """Names of the checks the output fails, in a fixed order; ``language`` is the output's, as identified."""
    source_words, output_words = _words(source), _words(output)
    checks = {
        "empty": not output.strip(),
        "repetition_loop": _loops(output_words),
        "length_ratio_outlier": _outlier(len(source_words), len(output_words)),
        "untranslated_copy": bool(source_words) and source_words == output_words,
        "wrong_language": _not_english(output, language),
    }
    return [name for name, fails in checks.items() if fails]


def _not_english(output: str, language: str) -> bool:
    return bool(output.strip()) and language != ENGLISH


def _words(text: str) -> list[str]:
    return [str(word) for word in _WORD.findall(unicodedata.normalize("NFKC", text).casefold())]


def _loops(words: list[str]) -> bool:
    for period in _LOOP_PERIODS:
        run = 0
        for index in range(period, len(words)):
            run = run + 1 if words[index] == words[index - period] else 0
            if run >= period * (_LOOP_REPEATS - 1):
                return True
    return False


def _outlier(source_words: int, output_words: int) -> bool:
    low, high = _RATIO
    return source_words > 0 and not low <= output_words / source_words <= high
