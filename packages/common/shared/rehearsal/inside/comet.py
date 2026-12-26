"""Stand-in for COMET: every translation scores 0.5."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any


def download_model(name: str) -> str:
    return name


def load_from_checkpoint(_path: str) -> SimpleNamespace:
    return SimpleNamespace(predict=_predict)


def _predict(data: list[dict[str, str]], **_: Any) -> SimpleNamespace:
    return SimpleNamespace(scores=[0.5] * len(data))
