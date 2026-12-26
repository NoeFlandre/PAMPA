"""Stand-in for mT5: a model that scores every row 5."""

from __future__ import annotations

from typing import Any

from torch import Tensor

MT5Config = MT5Stack = object


class _Scorer:
    def to(self, _device: str) -> _Scorer:
        return self

    def eval(self) -> _Scorer:
        return self

    def __call__(self, ids: Tensor, _mask: Tensor) -> Tensor:
        return Tensor([5.0] * len(ids.array))


class MT5PreTrainedModel:
    """The base of MetricX's class: loading it gives the scorer."""

    @classmethod
    def from_pretrained(cls, _name: str, **_: Any) -> _Scorer:
        return _Scorer()
