"""Exact cosine nearest-neighbour search on one GPU (on a processor in the engine checks)."""

from __future__ import annotations

import numpy as np

QUERY_CHUNK = 1024
# Keys are scored a slice at a time, so a pool of millions never needs one
# similarity matrix of every query chunk against every key.
KEY_CHUNK = 1 << 21


class GpuNearest:  # pragma: no cover
    """Top-k search over L2-normalised vectors, where a dot product is the cosine."""

    def __init__(self, device: str = "cuda") -> None:
        """Search on ``device``, in half precision."""
        self._device = device

    def __call__(self, queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the indices and similarities of each query's k nearest keys."""
        import torch

        on_gpu = torch.from_numpy(keys).to(self._device, torch.float16)
        indices, values = [], []
        for start in range(0, len(queries), QUERY_CHUNK):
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
