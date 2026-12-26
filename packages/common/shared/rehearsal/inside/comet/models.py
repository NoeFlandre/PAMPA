"""Stand-in for COMET's models: every translation scores 0.5."""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import standins

if TYPE_CHECKING:
    from pathlib import Path


class RegressionMetric:
    """The model class of COMET-22."""

    @classmethod
    def load_from_checkpoint(cls, path: Path, *, pretrained_model: str, **_: Any) -> RegressionMetric:
        standins.need_model(path.parent)
        standins.need_model(pretrained_model)
        return cls()

    def predict(self, data: list[dict[str, str]], **_: Any) -> SimpleNamespace:
        return SimpleNamespace(scores=[0.5] * len(data))
