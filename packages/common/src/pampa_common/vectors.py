"""Vectors of length one, the only place that divides by a length: a row of zeros must not become NaN."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from typing import Any

SMALLEST = 1e-12


def unit_rows(matrix: np.ndarray[Any, np.dtype[np.floating]]) -> np.ndarray[Any, np.dtype[np.floating]]:
    """Each row of ``matrix`` scaled to length one, in the same type. A row of zeros stays zeros."""
    return matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), SMALLEST)
