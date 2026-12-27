"""Stand-in for FAISS: the real index trains on thousands of vectors, this one keeps what it is given."""

from __future__ import annotations

from pathlib import Path

import numpy as np

METRIC_INNER_PRODUCT = 0


class Index:
    """The vectors and their ids."""

    def __init__(self, size: int) -> None:
        self.vectors, self.ids = np.zeros((0, size), np.float32), np.zeros(0, np.int64)

    def train(self, vectors: np.ndarray) -> None:
        assert len(vectors), "no vector to train on"

    def add_with_ids(self, vectors: np.ndarray, ids: np.ndarray) -> None:
        self.vectors, self.ids = np.vstack([self.vectors, vectors]), np.concatenate([self.ids, ids])


class IndexPreTransform(Index):
    """An index that rotates its vectors first. This stand-in never builds one."""


def index_factory(size: int, _factory: str, _metric: int) -> Index:
    return Index(size)


def write_index(index: Index, path: str) -> None:
    with Path(path).open("wb") as stream:
        np.savez(stream, vectors=index.vectors, ids=index.ids)
