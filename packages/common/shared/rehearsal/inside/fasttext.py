"""Stand-in for fastText: a text in capitals is English (`ctranslate2` writes those), any other is French."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace


def load_model(path: str) -> SimpleNamespace:
    """The language identifier."""
    assert Path(path).is_file()
    return SimpleNamespace(predict=_predict)


def _predict(texts: list[str], k: int) -> tuple[list[list[str]], list[list[float]]]:
    labels = ["__label__eng_Latn" if text == text.upper() else "__label__fra_Latn" for text in texts]
    return [[label] * k for label in labels], [[0.99] * k for _ in texts]
