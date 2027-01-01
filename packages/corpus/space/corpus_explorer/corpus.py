"""The explorer's data, as ``pampa-corpus explorer-build`` writes it: map cells, sentences, search index.

A ``Corpus`` answers the questions the app asks: what is in this cell, what matches this query vector (or
which of two queries a place leans to), where do the matches fall on the map, and which places read alike.
The index holds up to two vectors per sentence (its text and its English translation, under ids ``2 * row``
and ``2 * row + 1``), so a search returns each sentence once, with the better of its two scores.
"""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, ClassVar

import faiss
import numpy as np
import polars as pl
from scipy import sparse

from explorer_base.cache import Kept
from explorer_base.sample import Cell, Filter, Sample, keep

MIN_CELL_SENTENCES = 5  # cells with fewer relevant sentences are left off the map: too sparse to read
MIN_PLACES = 2  # a PCA of the places needs at least two
NPROBE = 48  # inverted lists visited per search with no filter
PLACE_MIN = 5  # texts with a vector a place needs for a colour in the PCA of a filter
SOURCES = ("website", "osm_description", "wikipedia", "wikivoyage")


def pooled(rows: pl.DataFrame, reduced: np.ndarray) -> tuple[list[str], np.ndarray]:
    """The mean vector of each ``cell`` of ``rows``, sorted by cell.

    It pools the cell's rows' means (``reduced[at]``), weighted by their texts with a vector (``embedded``).
    """
    rows = rows.sort("cell", "at")
    groups = rows.group_by("cell", maintain_order=True).agg(n=pl.len(), texts=pl.col("embedded").sum())
    # One sparse row of weights per cell, over its rows: a sum per cell in one product, unlike reduceat,
    # which is slow with hundreds of thousands of short groups.
    bounds = np.concatenate([[0], np.cumsum(groups["n"].to_numpy())])
    weights = rows["embedded"].to_numpy().astype(np.float32)
    cells = sparse.csr_array((weights, np.arange(rows.height), bounds), shape=(groups.height, rows.height))
    sums = cells @ reduced[rows["at"].to_numpy()].astype(np.float32)
    return groups["cell"].to_list(), sums / groups["texts"].to_numpy()[:, None]


def pca_colours(means: np.ndarray) -> list[str]:
    """Each row's first three principal components as a hex colour.

    Each channel is stretched between its 2nd and 98th percentile. An axis points to where its largest loading
    is positive, so that close filters get close colours; an axis along which the rows do not differ stays at
    zero.

    The axes are the top eigenvectors of the rows' covariance: the same as an SVD of the rows, and much
    quicker for hundreds of thousands of places.
    """
    centred = means - means.mean(axis=0)
    variance, vectors = np.linalg.eigh(centred.T.astype(np.float64) @ centred)
    variance, axes = variance[::-1][:3], vectors[:, ::-1][:, :3].T
    axes = axes * (variance[:, None] > 1e-12 * variance[0])
    axes *= np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
    scores = np.pad(centred @ axes.T, ((0, 0), (0, 3 - len(axes))))
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = np.clip((scores - low) / np.where(high > low, high - low, 1), 0, 1) * 255
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels.round().astype(int)]


class Corpus(Sample):
    """The data folder of one build, held in memory."""

    FILTERS: ClassVar[tuple[str, ...]] = ("source", "language")

    def __init__(self, folder: Path) -> None:
        self.manifest: dict = json.loads((folder / "manifest.json").read_text())
        self.cells = pl.read_parquet(folder / "cells.parquet").sort("relevant", descending=True)
        self.sentences = pl.read_parquet(folder / "sentences.parquet").with_row_index("row")
        self.index = faiss.read_index(str(folder / "index.faiss"))
        counts = self.sentences.group_by("language").len().sort(["len", "language"], descending=[True, False])
        self.languages: list[str] = counts["language"].to_list()
        self.relevant = int(self.cells["relevant"].sum())
        self.resolution = int(self.manifest["resolution"])  # the resolution of the map's own cells
        self.resolutions: list[int] = list(self.manifest["resolutions"])
        self.areas: dict[str, str] = self.manifest["areas"]  # the mean area of a cell, km², per resolution
        self.places = pl.read_parquet(folder / "places.parquet")  # per resolution: colour and vector row
        self.alike = np.load(folder / "places.npy").astype(np.float32)  # each place's vector, by its ``at``
        breakdown = pl.read_parquet(folder / "breakdown.parquet").with_row_index("at")
        self.breakdown = {  # per resolution: relevant sentences per cell, source and language
            key[0]: rows for key, rows in breakdown.partition_by("resolution", as_dict=True).items()
        }
        self.reduced = np.load(folder / "breakdown.npy")  # each breakdown row's mean vector on the main axes
        hexes = [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in self.places.select("r", "g", "b").iter_rows()]
        self.everything = self.places.select("resolution", "cell", pca=pl.Series(hexes, dtype=pl.String))
        self._layers = Kept(self._cells, 32)
        for resolution in self.resolutions:  # the map with no filter is ready at once, at every Detail size
            self._layers((), (), resolution)

    def _pca(self, sources: tuple[str, ...], languages: tuple[str, ...], resolution: int) -> pl.DataFrame:
        """The PCA colour (``pca``) of each ``cell`` at ``resolution`` for the sentences the filters keep.

        With no filter it is the PCA of every relevant text; otherwise, of the mean vector of each place with
        ``PLACE_MIN`` texts with a vector the filters keep. No colour without two such places.
        """
        if not sources and not languages:
            return self.everything.filter(pl.col("resolution") == resolution).select("cell", "pca")
        rows = keep(self.breakdown[resolution], self.FILTERS, (sources, languages))
        enough = rows.filter((pl.col("embedded").sum().over("cell") >= PLACE_MIN) & (pl.col("embedded") > 0))
        if enough["cell"].n_unique() < MIN_PLACES:
            return pl.DataFrame(schema={"cell": pl.String, "pca": pl.String})
        cells, means = pooled(enough, self.reduced)
        return pl.DataFrame({"cell": cells, "pca": pca_colours(means)})

    def layers(self, *filters: Filter, resolution: int | None = None) -> list[tuple]:
        """The map's layers for the sentences the filters keep, one row per cell.

        Each row is ``(cell, relevant sentences, PCA colour or None, most frequent language, source with the
        most sentences)``.
        """
        return self._kept(*filters, resolution=resolution).rows()

    def _kept(
        self, sources: Filter = None, languages: Filter = None, *, resolution: int | None
    ) -> pl.DataFrame:
        """``layers`` as a frame, computed once per filter and resolution, whatever the order of choices.

        Every source is no filter, and so is no source.
        """
        resolution = self.resolution if resolution is None else resolution
        sources = tuple(sorted(sources or ()))
        sources = () if set(sources) == set(SOURCES) else sources
        return self._layers(sources, tuple(sorted(languages or ())), resolution)

    def _cells(self, sources: tuple[str, ...], languages: tuple[str, ...], resolution: int) -> pl.DataFrame:
        """The rows of ``layers``, most relevant sentences first."""
        rows = keep(self.breakdown[resolution], self.FILTERS, (sources, languages))
        totals = rows.group_by("cell").agg(relevant=pl.col("relevant").sum())
        top = {
            name: rows.group_by("cell", name)
            .agg(n=pl.col("relevant").sum())
            .sort(["n", name], descending=[True, False])
            .unique("cell", keep="first", maintain_order=True)
            .select("cell", name)
            for name in ("language", "source")
        }
        colours = self._pca(sources, languages, resolution)
        totals = totals.filter(pl.col("relevant") >= MIN_CELL_SENTENCES)
        out = totals.join(top["language"], on="cell").join(top["source"], on="cell")
        return (
            out.join(colours, on="cell", how="left")
            .sort("relevant", descending=True)
            .select("cell", "relevant", "pca", "language", "source")
        )

    def similar(
        self,
        cell: Cell,
        *filters: Filter,
        resolution: int | None = None,
        k: int = 40,
    ) -> pl.DataFrame:
        """The ``k`` places at ``resolution`` the filters keep whose sentences read most like ``cell``'s.

        Rows are (``cell``, ``similarity``), closest first; none when ``cell`` has too few sampled sentences.
        """
        resolution = self.resolution if resolution is None else resolution
        same = self.places.filter(pl.col("resolution") == resolution)
        at = same.filter(pl.col("cell") == cell)["at"]
        if at.len() == 0:
            return pl.DataFrame(schema={"cell": pl.String, "similarity": pl.Float32})
        # The vectors of one size follow each other in the file: a slice reads them without a copy.
        scores = self.alike[same["at"][0] : same["at"][-1] + 1] @ self.alike[at[0]]
        kept = self._kept(*filters, resolution=resolution)["cell"].implode()
        found = same.select("cell", similarity=pl.Series(scores)).filter(
            (pl.col("cell") != cell) & pl.col("cell").is_in(kept)
        )
        return found.sort("similarity", descending=True).head(k)

    def has_cell(self, cell: Cell, resolution: int | None = None) -> bool:
        """Whether ``cell`` holds any relevant sentence of the release at ``resolution``."""
        resolution = self.resolution if resolution is None else resolution
        at = self.breakdown[resolution].filter(pl.col("cell") == cell)
        return at.height > 0

    def cell_info(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> dict | None:
        """A cell's relevant sentences the filters keep, in total (``relevant``) and per source.

        ``None`` when there are none.
        """
        resolution = self.resolution if resolution is None else resolution
        at = self.breakdown[resolution].filter(pl.col("cell") == cell)
        rows = keep(at, self.FILTERS, filters)
        if rows.height == 0:
            return None
        info = {"relevant": int(rows["relevant"].sum())}
        info.update({s: int(rows.filter(pl.col("source") == s)["relevant"].sum()) for s in SOURCES})
        return info

    def search(self, vector: np.ndarray, k: int = 50, *filters: Filter) -> pl.DataFrame:
        """The ``k`` sentences the filters keep closest to ``vector`` (unit length), best first.

        Each comes once, with its better ``score``. A sentence has at most two vectors, so the
        best ``2 * k`` vectors hold the best ``k`` sentences.
        """
        scores, ids = self.index.search(
            np.asarray(vector, np.float32)[None], 2 * k, params=self._among(filters)
        )
        found = pl.DataFrame({"row": ids[0] // 2, "score": scores[0]}).filter(pl.col("row") >= 0)
        best = found.group_by("row").agg(pl.col("score").max()).cast({"row": pl.UInt32})
        best = best.sort(["score", "row"], descending=[True, False]).head(k)
        return self.sentences[best["row"]].with_columns(best["score"])

    def _among(self, filters: Sequence[Filter]) -> faiss.SearchParametersPreTransform:
        """How the index searches: its closest lists, or with a filter the kept sentences of every list.

        The closest lists may hold few sentences of a rare source or language, or none. The index compares the
        query with the kept sentences alone, so visiting every list stays quick.
        """
        lists: dict[str, Any] = {"nprobe": NPROBE}
        if any(filters):
            rows = keep(self.sentences.select("row", *self.FILTERS), self.FILTERS, filters)["row"].to_numpy()
            kept = np.zeros((self.sentences.height, 2), dtype=bool)  # by vector id: the text, its translation
            kept[rows] = True
            bits = np.packbits(kept, bitorder="little")
            every = faiss.extract_index_ivf(self.index).nlist
            lists = {"nprobe": every, "sel": faiss.IDSelectorBitmap(bits)}  # ty: ignore[missing-argument, invalid-argument-type]
        # faiss takes these as its documentation says, but its type stubs do not know them.
        return faiss.SearchParametersPreTransform(index_params=faiss.SearchParametersIVF(**lists))  # ty: ignore[unknown-argument]
