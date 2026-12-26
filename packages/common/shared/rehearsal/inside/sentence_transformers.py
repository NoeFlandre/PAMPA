"""Stand-in for sentence-transformers: a text's vector comes from its hash."""

from __future__ import annotations

from typing import Any

import numpy as np
import standins


class SentenceTransformer:
    """An encoder on the GPU."""

    max_seq_length = 0

    def __init__(self, _name: str, **_: Any) -> None:
        standins.need_gpu()

    def encode(self, texts: list[str], prompt: str, **_: Any) -> np.ndarray:
        """One unit vector per text."""
        return np.stack([standins.vector(prompt + text, 1024) for text in texts])
