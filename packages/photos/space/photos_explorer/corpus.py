"""The photos as the explorer asks for them: the questions of the corpus explorer's data, about photos.

A ``Corpus`` answers what is in a cell, which photos match a query vector, where the matches fall on the map,
which places read alike, which of two queries a place leans to, and a random place. A photo counts once in a
search, with the better score of its two captions (Gemma's and LFM's), as a corpus sentence counts once.
Map layers use the same shape as the corpus: the cell's count, a PCA colour and its most frequent platform.
The only filter is the platform.

Counts are over every openly licensed photo of the dataset (``counts.parquet``), as are the places' mean
caption vectors (``means.parquet``); the photos listed and searched are the sample. The means are held as one
float32 matrix per Detail size and pooled with NumPy, so a new Detail size or platform filter takes seconds at
most.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Any, ClassVar

import h3
import numpy as np
import polars as pl

from explorer_base.sample import Cell, Filter, Sample, keep
from photos_explorer.catalog import MODELS, Catalog

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

RESOLUTIONS = (2, 3, 4, 5, 6)  # the Detail sizes: the sample is drawn at H3 4 and has a cell column for each
RESOLUTION = 4  # the sample's own cells, and the map's default
MIN_CELL_PHOTOS = 5  # cells with fewer photos are left off the map: too sparse to read
CHUNK = 16_384  # rows of mean vectors added at once when pooling, to bound the memory of a pool
PCA_FIT = 50_000  # places whose covariance gives the PCA axes, at most
CANDIDATES = 2_000  # vector scores kept per search, before the best per photo
ZOOM_TO_RESOLUTION = ((2.5, 2), (3.5, 3), (4.5, 4), (5.5, 5))  # map zoom below which each Detail size shows
PLACES_KEPT = 3  # pools of place vectors kept for similar places: the last platform filters and Detail sizes
SHOWN_PER_CELL = 24  # photos listed for a cell, drawn at random when it has more
_SIMILAR = {"cell": pl.String, "similarity": pl.Float32}  # the columns of ``Corpus.similar``
PLATFORMS = (
    "flickr",
    "inaturalist",
    "mapillary",
    "wikimedia",
    "snapshotusa",
    "wildobs",
    "iwildcam",
    "wildlife_insights",
)


def resolution_for_zoom(zoom: float) -> int:
    """The Detail size for a map zoom: coarser when zoomed out, finer when zoomed in."""
    return next((r for limit, r in ZOOM_TO_RESOLUTION if zoom < limit), max(RESOLUTIONS))


def _no_places() -> pl.DataFrame:
    """No similar places: a cell without a mean, or too sparse to have one."""
    return pl.DataFrame(schema=_SIMILAR)


def _platforms(filters: Sequence[Filter]) -> tuple[str, ...]:
    """The platforms the page's only filter keeps, sorted. None is no filter."""
    return tuple(sorted(filters[0] or ())) if filters else ()


def _unit(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def _pca_colours(means: np.ndarray) -> list[str]:
    """Each row's first three principal components as a hex colour.

    Each channel is stretched between its 2nd and 98th percentile. An axis points to where its largest loading
    is positive, so that close filters get close colours; a flat axis stays at 0. The axes are the top
    eigenvectors of the covariance of at most ``PCA_FIT`` rows, evenly spaced: as good, and much quicker than
    an SVD of hundreds of thousands of places.
    """
    fit = means[:: -(-len(means) // PCA_FIT)]
    centre = fit.mean(axis=0)
    covariance = np.zeros((means.shape[1], means.shape[1]))
    for start in range(0, len(fit), CHUNK):
        part = fit[start : start + CHUNK] - centre
        covariance += part.T @ part
    variance, vectors = np.linalg.eigh(covariance)
    variance, axes = variance[::-1][:3], vectors[:, ::-1][:, :3].T
    axes = axes * (variance > 1e-6 * variance[0])[:, None]
    axes *= np.where(axes[np.arange(len(axes)), np.abs(axes).argmax(axis=1)] < 0, -1, 1)[:, None]
    scores = means @ axes.T - centre @ axes.T
    low, high = np.percentile(scores, [2, 98], axis=0)
    channels = np.clip((scores - low) / np.where(high > low, high - low, 1), 0, 1) * 255
    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in channels.round().astype(int)]


class Places:
    """The full-data mean caption vectors of the places of one Detail size, pooled for any platform filter.

    ``rows`` has one row per cell and platform: ``cell``, ``platform``, ``photos`` and ``vector``, the mean of
    its photos' unit caption vectors. Each row is kept multiplied by its photos, so the sum of a cell's rows
    over some platforms points to the mean of those photos.
    """

    def __init__(self, rows: pl.DataFrame) -> None:
        dims = len(rows["vector"][0]) if rows.height else 0
        self.cells, self.code = np.unique(rows["cell"].to_numpy(), return_inverse=True)
        self.platform = rows["platform"].to_numpy()
        self.photos = rows["photos"].to_numpy()
        self.weighted = rows["vector"].list.to_array(dims).to_numpy(writable=True)
        self.weighted *= self.photos[:, None].astype(np.float32)
        # Rows in cell order, and each row's rank in its cell: the rows of one rank are of distinct cells.
        order = np.argsort(self.code, kind="stable")
        ordered = self.code[order]
        self.rank = np.empty_like(self.code)
        self.rank[order] = np.arange(len(ordered)) - np.searchsorted(ordered, ordered)

    def pool(self, platforms: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """The places with enough photos of ``platforms``, sorted, and the unit mean of their caption vectors.

        A place needs ``MIN_CELL_PHOTOS`` photos of those platforms; no platform keeps them all.
        """
        kept = np.isin(self.platform, platforms) if platforms else np.ones(len(self.code), dtype=bool)
        totals = np.bincount(self.code[kept], weights=self.photos[kept], minlength=len(self.cells))
        places = totals >= MIN_CELL_PHOTOS
        slot = np.cumsum(places) - 1
        sums = np.zeros((int(places.sum()), self.weighted.shape[1]), dtype=np.float32)
        rows = kept & places[self.code]
        for rank in range(int(self.rank.max(initial=-1)) + 1):
            at = np.flatnonzero(rows & (self.rank == rank))
            for start in range(0, len(at), CHUNK):
                part = at[start : start + CHUNK]
                sums[slot[self.code[part]]] += self.weighted[part]
        return self.cells[places], _unit(sums)


def _full_data(folder: Path, resolutions: Sequence[int]) -> tuple[dict[int, pl.DataFrame], dict[int, Places]]:
    """Per Detail size, the photos of every cell and platform of the dataset, and the places' mean vectors.

    The means are read a Detail size at a time, to bound the memory.
    """
    counts = pl.read_parquet(folder / "counts.parquet")
    means = pl.scan_parquet(folder / "means.parquet")
    return (
        {r: counts.filter(pl.col("resolution") == r) for r in resolutions},
        {r: Places(means.filter(pl.col("resolution") == r).collect()) for r in resolutions},
    )


class Corpus(Sample):
    """The sample of one revision, in memory: photos, both caption vectors, thumbnails and the cells."""

    FILTERS: ClassVar[tuple[str, ...]] = ("platform",)

    def __init__(self, folder: Path, catalog: Catalog | None = None) -> None:
        self.catalog = catalog or Catalog(folder)
        self.resolution = RESOLUTION
        self.resolutions: list[int] = list(RESOLUTIONS)
        self.sentences = self.catalog.photos.with_row_index("row")
        self.sampled = self.sentences.height
        self.counts, self.means = _full_data(folder, self.resolutions)
        self.total = int(self.counts[self.resolution]["photos"].sum())
        self.areas = {str(r): f"{h3.average_hexagon_area(r, unit='km^2'):,.0f}" for r in self.resolutions}
        self.manifest: dict[str, Any] = {
            "model": "microsoft/harrier-oss-v1-0.6b",
            "resolution": self.resolution,
            "resolutions": self.resolutions,
            "areas": self.areas,
            "revision": self.catalog.revision,
        }
        # Caption vectors: row 2*i is photo i's Gemma caption, row 2*i+1 its LFM caption.
        stacked = np.stack([self.catalog.vectors[m] for m in MODELS], axis=1).reshape(
            -1, self.catalog.vectors[MODELS[0]].shape[1]
        )
        self.index = _unit(stacked).astype(np.float32)
        # Pools are big (about 1 GB at the finest size): only the last few, for similar places, are kept.
        # Colours are small: many are.
        self.places = functools.lru_cache(maxsize=PLACES_KEPT)(self._places)
        self.pca = functools.lru_cache(maxsize=32)(self._pca)
        for resolution in self.resolutions:  # the map with no filter, at any Detail size, is ready at once
            self.pca((), resolution)

    def _places(self, platforms: tuple[str, ...], resolution: int) -> tuple[np.ndarray, np.ndarray]:
        """The places of ``resolution`` the platforms keep, and their unit mean caption vectors."""
        return self.means[resolution].pool(platforms)

    def _pca(self, platforms: tuple[str, ...], resolution: int) -> dict[str, str]:
        """The PCA colour of each place at ``resolution`` for the photos of ``platforms`` (all when empty).

        It is the PCA of the places' full-data mean caption vectors over those platforms, at any Detail size.
        No colour without two places.
        """
        cells, vectors = self.means[resolution].pool(platforms)
        if len(cells) < 2:  # noqa: PLR2004 (a PCA needs two places)
            return {}
        return dict(zip(cells.tolist(), _pca_colours(vectors), strict=True))

    def layers(self, *filters: Filter, resolution: int | None = None) -> list[tuple]:
        """The map's layers for the photos the platforms keep, at ``resolution``.

        One row per cell: ``(cell, photos, PCA colour or None, most frequent platform)``, most photos first.
        Counts are over every open photo; cells with fewer than ``MIN_CELL_PHOTOS`` are left off.
        """
        resolution = self.resolution if resolution is None else resolution
        rows = keep(self.counts[resolution], self.FILTERS, filters)
        totals = rows.group_by("cell").agg(relevant=pl.col("photos").sum())
        totals = totals.filter(pl.col("relevant") >= MIN_CELL_PHOTOS)
        top = (
            rows.group_by("cell", "platform")
            .agg(n=pl.col("photos").sum())
            .sort(["n", "platform"], descending=[True, False])
            .unique("cell", keep="first", maintain_order=True)
            .select("cell", "platform")
        )
        pca = self.pca(_platforms(filters), resolution)
        out = totals.join(top, on="cell").with_columns(
            pca=pl.col("cell").replace_strict(pca, default=None, return_dtype=pl.String)
        )
        return out.sort("relevant", descending=True).select("cell", "relevant", "pca", "platform").rows()

    def similar(
        self, cell: Cell, *filters: Filter, resolution: int | None = None, k: int = 40
    ) -> pl.DataFrame:
        """The ``k`` places of ``cell``'s size the platforms keep whose photos read most like ``cell``'s.

        Both sides are the places' full-data mean caption vectors over the photos of those platforms, at
        ``resolution`` (the map's own size when None). Returns ``cell`` and ``similarity``, closest first.
        """
        resolution = self.resolution if resolution is None else resolution
        cells, vectors = self.places(_platforms(filters), resolution)
        at = int(np.searchsorted(cells, cell))
        if at == len(cells) or cells[at] != cell:
            return _no_places()
        scores = vectors @ vectors[at]
        scores[at] = -np.inf
        order = np.argsort(-scores, kind="stable")[: min(k, len(cells) - 1)]
        return pl.DataFrame({"cell": cells[order].tolist(), "similarity": scores[order]}, schema=_SIMILAR)

    def search(self, vector: np.ndarray, k: int = 50, *filters: Filter) -> pl.DataFrame:
        """The ``k`` photos closest to ``vector`` (unit length), best first, each photo once.

        A photo scores with its better caption.
        """
        scores = self.index @ np.asarray(vector, np.float32)
        top = np.argpartition(-scores, min(CANDIDATES, scores.size - 1))[:CANDIDATES]
        found = pl.DataFrame({"row": top // 2, "score": scores[top]})
        best = found.group_by("row").agg(pl.col("score").max())
        hits = self.sentences.join(best, on="row").sort(["score", "row"], descending=[True, False])
        return keep(hits, self.FILTERS, filters).head(k)

    def has_cell(self, cell: Cell, resolution: int | None = None) -> bool:
        """Whether ``cell`` holds any photo at ``resolution``."""
        column = self.column(resolution)
        return self.sentences.filter(pl.col(column) == cell).height > 0

    def cell_info(self, cell: Cell, *filters: Filter, resolution: int | None = None) -> dict | None:
        """A cell's photos the filters keep; ``None`` when none.

        As the map counts them, every open photo of the dataset, in total (``relevant``) and per platform; and
        how many of them are in the sample (``sampled``).
        """
        resolution = self.resolution if resolution is None else resolution
        rows = keep(self.counts[resolution].filter(pl.col("cell") == cell), self.FILTERS, filters)
        if rows.height == 0:
            return None
        per_platform = dict(rows.group_by("platform").agg(pl.col("photos").sum()).iter_rows())
        return {
            "relevant": int(rows["photos"].sum()),
            "sampled": self.in_cell(cell, *filters, resolution=resolution).height,
            **{p: per_platform.get(p, 0) for p in PLATFORMS},
        }

    def sample_in_cell(
        self,
        cell: Cell,
        rng: np.random.Generator,
        *filters: Filter,
        resolution: int | None = None,
    ) -> pl.DataFrame:
        """Up to ``SHOWN_PER_CELL`` photos of ``cell``, drawn at random: a coarse cell has many."""
        rows = self.in_cell(cell, *filters, resolution=resolution)
        if rows.height <= SHOWN_PER_CELL:
            return rows
        return rows[np.sort(rng.choice(rows.height, size=SHOWN_PER_CELL, replace=False)).tolist()]

    def thumb(self, row: int) -> bytes:
        """The WebP thumbnail of the photo at ``row``."""
        return self.catalog.thumb(row)
