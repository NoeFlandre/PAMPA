"""Stand-in for Transformers: a token is a character, and a vector comes from a hash."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import standins
from torch import Tensor


class _Inputs(dict):
    """A batch of tokenized texts, read by key or by name."""

    __getattr__ = dict.__getitem__

    def to(self, *_: Any) -> _Inputs:
        return self


class AutoTokenizer(standins.Tokenizer):
    """A model's tokenizer."""

    @classmethod
    def from_pretrained(cls, folder: Any, **_: Any) -> AutoTokenizer:
        standins.need_model(folder)
        return cls()

    def __call__(self, texts: str | list[str], **_: Any) -> _Inputs:
        """Each text between its two marks, as NLLB's language and end tokens."""
        if isinstance(texts, str):
            return _Inputs(input_ids=[1, *standins.codes(texts), 2])
        marked = [[1, *standins.codes(one), 2] for one in texts]
        return _Inputs(input_ids=marked, texts=list(texts))


class AutoProcessor(AutoTokenizer):
    """A vision model's processor: it turns images into numbers, or texts into tokens."""

    @property
    def tokenizer(self) -> AutoProcessor:
        return self

    def __call__(self, *_: Any, images: list[Any] = (), text: list[str] = (), **__: Any) -> _Inputs:
        if images:
            return _Inputs(pixel_values=_Pixels(images))
        return _Inputs(texts=list(text))


class _Pixels:
    def __init__(self, images: list[Any]) -> None:
        self.images = images

    def to(self, *_: Any) -> _Pixels:
        return self


def _pooled(keys: list[str], size: int) -> SimpleNamespace:
    return SimpleNamespace(pooler_output=Tensor(np.stack([standins.vector(key, size) for key in keys])))


class AutoModel:
    """A model that gives a vector for each text or image."""

    SIGLIP, HARRIER = 768, 1024
    logit_scale, logit_bias = Tensor(4.7), Tensor(-16.0)

    @classmethod
    def from_pretrained(cls, folder: Any, **_: Any) -> AutoModel:
        standins.need_model(folder)
        return cls()

    def eval(self) -> AutoModel:
        return self

    def to(self, *_: Any) -> AutoModel:
        return self

    def __call__(self, *, texts: list[str], **_: Any) -> SimpleNamespace:
        standins.compute(texts)
        vectors = np.stack([standins.vector(text, self.HARRIER) for text in texts])
        return SimpleNamespace(last_hidden_state=Tensor(vectors[:, None, :]))

    def get_image_features(self, *, pixel_values: _Pixels) -> SimpleNamespace:
        return _pooled([image.tobytes().hex() for image in pixel_values.images], self.SIGLIP)

    def get_text_features(self, *, texts: list[str], **_: Any) -> SimpleNamespace:
        return _pooled(texts, self.SIGLIP)
