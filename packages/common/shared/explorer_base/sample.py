"""The questions both explorers ask their data: rows of a sample, each in an H3 cell at every Detail size."""

import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, ClassVar, NewType

import numpy as np
import polars as pl

EARTH_RADIUS = 6371.0088  # km, its mean

# An H3 cell, as the hex string h3 writes (``841fb47ffffffff``): never a place's name or a row's id.
Cell = NewType("Cell", str)
Filter = Sequence[str] | None  # the values a filter keeps. An empty or missing one keeps everything.


def keep(frame: pl.DataFrame, columns: Sequence[str], filters: Sequence[Filter]) -> pl.DataFrame:
    """``frame`` restricted to the values that each of ``filters`` keeps in its column of ``columns``."""
    for column, values in zip(columns, filters, strict=False):
        if values:
            frame = frame.filter(pl.col(column).is_in(list(values)))
    return frame


class Sample(ABC):
    """An app's data. Every ``*filters`` takes one filter per column of ``FILTERS``, in order.

    A ``resolution`` is the H3 resolution of a Detail size: the map's own, ``self.resolution``, when None.
    """

    FILTERS: ClassVar[tuple[str, ...]]  # the columns of ``sentences`` the page filters by
    sentences: pl.DataFrame  # the sample: ``row``, ``lat``, ``lon``, ``cell`` and ``cell_r<n>`` ...
    manifest: dict[str, Any]
    resolution: int
    resolutions: list[int]
    areas: dict[str, str]  # the mean area of a cell, km², per resolution

    @abstractmethod
    def layers(self, *filters: Filter, resolution: int | None = None) -> list[tuple]:
        """The map's cells the filters keep: (cell, count, PCA colour or None, ..., main source)."""

    @abstractmethod
    def search(self, vector: np.ndarray, k: int, *filters: Filter) -> pl.DataFrame:
        """The ``k`` rows closest to ``vector`` (unit length), best first, with their ``score``."""

    @abstractmethod
    def similar(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> pl.DataFrame:
        """The places that read most like ``cell``: ``cell`` and ``similarity``, closest first."""

    @abstractmethod
    def has_cell(self, cell: Cell, resolution: int | None = None) -> bool:
        """Whether ``cell`` holds anything at ``resolution``, whatever the filters."""

    @abstractmethod
    def cell_info(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> dict | None:
        """What the filters keep of ``cell``: its total (``relevant``) and each source's, or ``None``."""

    def column(self, resolution: int | None = None) -> str:
        """The column of the sample's cells at ``resolution`` (the map's own is ``cell``)."""
        return "cell" if resolution in {None, self.resolution} else f"cell_r{resolution}"

    def in_cell(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> pl.DataFrame:
        """The rows of the sample inside ``cell`` at ``resolution``, in sample order."""
        inside = self.sentences.filter(pl.col(self.column(resolution)) == cell)
        return keep(inside, self.FILTERS, filters)

    def near(self, lat: float, lon: float, radius_km: float) -> pl.DataFrame:
        """The ``row`` of everything at most ``radius_km`` from a point, and its distance ``km``.

        Closest first, by great circle.
        """
        north, east = (pl.col("lat") - lat).radians(), (pl.col("lon") - lon).radians()
        shrink = pl.col("lat").radians().cos() * math.cos(math.radians(lat))
        chord = (north / 2).sin() ** 2 + shrink * (east / 2).sin() ** 2
        km = 2 * EARTH_RADIUS * chord.sqrt().arcsin()
        return self.sentences.select("row", km=km).filter(pl.col("km") <= radius_km).sort("km", "row")

    def per_cell(self, hits: pl.DataFrame, resolution: int | None = None) -> pl.DataFrame:
        """``cell``, matches ``n`` and ``best`` score per cell of ``hits`` at ``resolution``.

        Most matches first.
        """
        column = self.column(resolution)
        cells = hits.group_by(column).agg(n=pl.len().cast(pl.Int64), best=pl.col("score").max())
        return cells.rename({column: "cell"}).sort(["n", "best"], descending=True)

    def compare(self, first: np.ndarray, second: np.ndarray, k: int, *filters: Filter) -> pl.DataFrame:
        """Per cell among the ``k`` best matches of either query, how much it leans to the first.

        Each query's best score there (its weakest kept match where it has none), and ``lean``, the first's
        minus the second's. First-leaning first.
        """

        def best(vector: np.ndarray, name: str) -> tuple[pl.DataFrame, float]:
            hits = self.search(vector, k, *filters)
            floor = float(hits["score"].to_numpy().min()) if hits.height else 0.0
            return self.per_cell(hits).select("cell", pl.col("best").alias(name)), floor

        (left, floor_first), (right, floor_second) = best(first, "first"), best(second, "second")
        both = left.join(right, on="cell", how="full", coalesce=True).with_columns(
            pl.col("first").fill_null(floor_first), pl.col("second").fill_null(floor_second)
        )
        lean = both.with_columns(lean=pl.col("first") - pl.col("second"))
        return lean.sort(["lean", "cell"], descending=[True, False])

    def surprise(
        self, rng: np.random.Generator, *filters: Filter, resolution: int | None = None
    ) -> Cell | None:
        """A random cell with a row the filters keep, every such cell as likely. ``None`` when none has."""
        cells = keep(self.sentences, self.FILTERS, filters)[self.column(resolution)].unique().sort()
        return Cell(cells[int(rng.integers(cells.len()))]) if cells.len() else None
