"""Exact nearest-neighbour search over L2-normalised vectors, where a dot product is the cosine.

Two searches with one signature (``knn.Nearest``). ``CpuNearest`` runs on any computer: it keeps the
similarities in float32 and gives a tie to the earlier key, so a run gives the same neighbours again.
``GpuNearest`` needs a GPU and rounds the similarities to float16, as in the published results, so two
keys closer than about 0.0005 may swap.
"""

from __future__ import annotations

import numpy as np
from pampa_common.log import counted

QUERY_CHUNK = 1024
# Keys are scored a slice at a time, so a pool of millions never needs one
# similarity matrix of every query chunk against every key.
KEY_CHUNK = 1 << 21
# Queries scored at once on the CPU: against 80,000 keys, one block of similarities takes 80 MB.
CPU_QUERY_CHUNK = 256


class CpuNearest:
    """Top-k search on the CPU, with NumPy."""

    def __call__(self, queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the indices and similarities of each query's k nearest keys, nearest first."""
        # The corpus stores its vectors in float16, which NumPy multiplies slowly and rounds at each step.
        queries, keys = queries.astype(np.float32, copy=False), keys.astype(np.float32, copy=False)
        found = np.empty((len(queries), k), dtype=np.int64)
        similarities = np.empty((len(queries), k), dtype=np.float32)
        for start in counted(range(0, len(queries), CPU_QUERY_CHUNK), "groups of texts searched"):
            block = queries[start : start + CPU_QUERY_CHUNK] @ keys.T
            for row, scores in enumerate(block, start):
                found[row] = _top(scores, k)
                similarities[row] = scores[found[row]]
        return found, similarities


def _top(scores: np.ndarray, k: int) -> np.ndarray:
    """Return the positions of the k highest scores, highest first; the earlier position wins a tie."""
    lowest = np.partition(scores, -k)[-k]
    candidates = np.flatnonzero(scores >= lowest)
    return candidates[np.argsort(-scores[candidates], kind="stable")][:k]


class GpuNearest:  # pragma: no cover
    """Top-k search on one GPU, in float16."""

    def __init__(self, device: str = "cuda") -> None:
        """Search on ``device``, in half precision."""
        self._device = device

    def __call__(self, queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the indices and similarities of each query's k nearest keys."""
        import torch

        on_gpu = torch.from_numpy(keys).to(self._device, torch.float16)
        indices, values = [], []
        for start in counted(range(0, len(queries), QUERY_CHUNK), "groups of texts searched"):
            chunk = torch.from_numpy(queries[start : start + QUERY_CHUNK])
            chunk = chunk.to(self._device, torch.float16)
            found, scores = [], []
            for first in range(0, len(keys), KEY_CHUNK):
                part = (chunk @ on_gpu[first : first + KEY_CHUNK].T).topk(min(k, len(keys) - first), dim=1)
                found.append(part.indices + first)
                scores.append(part.values)
            top = torch.cat(scores, dim=1).topk(k, dim=1)
            indices.append(torch.cat(found, dim=1).gather(1, top.indices).cpu().numpy())
            values.append(top.values.float().cpu().numpy())
        return np.concatenate(indices), np.concatenate(values)
