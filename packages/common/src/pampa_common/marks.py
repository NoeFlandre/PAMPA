"""Pass marks: a run compared with the published results, one line per mark, and an exit status.

A check of the real models (after a library update, say) makes some published answers again. They are rarely
all identical: the order of a batch or the kind of GPU changes the last digits. So each mark says how much of
them must be.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from pampa_common.log import say

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy as np

MIN_COSINE, MEAN_COSINE = 0.99, 0.999  # those of the Assessment's canary (``pampa_assessment.embedding``)


@dataclass(frozen=True)
class Mark:
    """One number of a comparison, and the least it may be. Without ``at_least``, it is only told."""

    what: str
    value: float
    at_least: float | None = None

    @property
    def passes(self) -> bool:
        """Whether the number is high enough. One that is not a number never is."""
        return self.at_least is None or self.value >= self.at_least

    @property
    def line(self) -> str:
        """The line of the report."""
        if self.at_least is None:
            return f"NOTE: {self.what}: {self.value:.4f}"
        verdict = "PASS" if self.passes else "FAIL"
        return f"{verdict}: {self.what}: {self.value:.4f} (at least {self.at_least})"


def share(part: int, whole: int) -> float:
    """``part`` of ``whole``, from 0 to 1: 0 when there is nothing, so that an empty run never passes."""
    return part / whole if whole else 0.0


def vector_marks(published: np.ndarray, made: np.ndarray) -> list[Mark]:
    """How close the vectors ``made`` are to the ``published`` ones, row by row. No row never passes."""
    old, new = (rows.astype("float32") for rows in (published, made))
    cosines = (old * new).sum(axis=1) / ((old**2).sum(axis=1) * (new**2).sum(axis=1)) ** 0.5
    lowest, mean = (float(cosines.min()), float(cosines.mean())) if len(cosines) else (0.0, 0.0)
    return [
        Mark("lowest cosine with the published vector", lowest, MIN_COSINE),
        Mark("mean cosine with the published vector", mean, MEAN_COSINE),
    ]


def settle(marks: Iterable[Mark]) -> None:
    """Say every mark. Exits with status 1 if one fails."""
    marks = list(marks)
    for mark in marks:
        say(mark.line)
    if not all(mark.passes for mark in marks):
        raise SystemExit(1)
