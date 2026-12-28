"""Maps of each subset (the landscape subset and each platform), drawn as the maps of the inat card are drawn.

Two maps per subset, uploaded to layout.PHOTO_COUNTS and layout.PHOTO_PCA (assets/maps/):
  counts  photos per H3 cell (resolution 5, as every map of the PAMPA datasets)
  pca     the mean SigLIP2 embedding of each H3 cell (resolution 5), projected on the 3 first principal
          components of all cells, weighted by their photos (up to FULL_COUNT), as red, green, blue; cells
          with fewer photos are drawn fainter

The landscape subset comes from pampa_photos.fetch.landscape and pampa_photos.embed.landscape_embeddings; a
platform's photos come from its data shards (lat, lon) and its embeddings.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos maps  (option: --source S)
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
from pampa_common.log import counted, stage
from pampa_common.world import MAP_RESOLUTION

from pampa_photos import hub, layout, reads
from pampa_photos.config import work_root
from pampa_photos.contracts import STORED
from pampa_photos.embed.images import DIM
from pampa_photos.embed.landscape_embeddings import OUT_PREFIX, float_rows
from pampa_photos.fetch.landscape import SUBSET_COLUMNS, SUBSET_FILE, SUBSET_REPO, unique_photos
from pampa_photos.layout import ALL_SOURCES, LANDSCAPE
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    import pyarrow as pa

    from pampa_photos.hub import HubApi, HubFs

CELL_RESOLUTION = MAP_RESOLUTION  # about 250 km², the resolution of every map of the PAMPA datasets
FULL_COUNT = 15  # photos (or captions) a cell needs to be drawn at full colour; fewer are faded
FADE_FLOOR = 0.2  # the opacity of a cell with one photo: every cell stays visible
PLATFORMS: tuple[str, ...] = tuple(source for source in ALL_SOURCES if source != LANDSCAPE)
LANDSCAPE_LABEL = "the landscape subset of the source"
ASSETS = Path("dataset") / "assets"
_EMPTY_PHOTOS = pl.DataFrame(schema={"photo_id": pl.String, "lat": pl.Float64, "lon": pl.Float64})


def normalised(weights: np.ndarray | None, n: int) -> np.ndarray:
    """The weights of n rows scaled to sum to 1 (equal weights when there are none)."""
    if weights is None:
        return np.full(n, 1.0 / n)
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


def cell_weights(counts: np.ndarray) -> np.ndarray:
    """The weight of each cell in the principal axes: its photos up to FULL_COUNT."""
    return np.minimum(np.asarray(counts, dtype=float), FULL_COUNT)


def cell_alpha(counts: np.ndarray) -> np.ndarray:
    """The opacity of each cell: full from FULL_COUNT photos, FADE_FLOOR for a cell with fewer than one."""
    return np.clip(np.asarray(counts, dtype=float) / FULL_COUNT, FADE_FLOOR, 1.0)


def principal_axes(
    matrix: np.ndarray, components: int = 3, weights: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """(mean, axes): the weighted mean and the first principal axes (as columns) of the rows of `matrix`."""
    w = normalised(weights, len(matrix))
    mean = w @ matrix
    centred = matrix - mean
    values, vectors = np.linalg.eigh((centred * w[:, None]).T @ centred)
    return mean, vectors[:, np.argsort(values)[::-1][:components]]


def rgb_from_scores(scores: np.ndarray, low_pct: float = 1, high_pct: float = 99) -> np.ndarray:
    """Each score column scaled to [0, 1] between its low and high percentiles (clipped at both ends)."""
    low, high = np.percentile(scores, [low_pct, high_pct], axis=0)
    return np.clip((scores - low) / np.where(high > low, high - low, 1.0), 0.0, 1.0)


@stage("map of the photos")
def counts_map(cells: np.ndarray, counts: np.ndarray, path: Path, label: str) -> Path:
    """Photos per H3 cell (CELL_RESOLUTION), in log-spaced bins."""
    from pampa_common import worldmap

    return worldmap.counts_map(cells, counts, path, counts_caption(label))


def counts_caption(label: str) -> str:
    """The caption under a counts map."""
    return f"Photos of {label} per H3 cell (resolution {CELL_RESOLUTION}). Light grey: land with no photo."


@stage("map of what the photos show")
def pca_map(
    cells: np.ndarray, means: np.ndarray, path: Path, label: str, counts: np.ndarray | None = None
) -> Path:
    """Each H3 cell's mean embedding projected on the 3 first principal components of all cells.

    `counts` (photos per cell) weight the axes and fade thin cells; without them all cells count alike.
    """
    from pampa_common import worldmap

    counts = np.full(len(cells), float(FULL_COUNT)) if counts is None else counts
    mean, axes = principal_axes(means, weights=cell_weights(counts))
    rgb = rgb_from_scores((means - mean) @ axes)
    return worldmap.rgb_map(cells, np.column_stack([rgb, cell_alpha(counts)]), path, photo_pca_caption(label))


def photo_pca_caption(label: str) -> str:
    """The caption under a photo PCA map."""
    return (
        f"Mean SigLIP2 embedding of the photos of each H3 cell (resolution {CELL_RESOLUTION}) of {label}, "
        "projected on the 3 first principal components of the cells, weighted by their photos (up to "
        f"{FULL_COUNT}), as red, green and blue. Cells with fewer than {FULL_COUNT} photos are drawn "
        "fainter. Places with similar colours have similar photos; a colour has no fixed meaning."
    )


def _add_part(
    sums: np.ndarray, counts: np.ndarray, table: pa.Table, slot: dict[str, int], dim: int = DIM
) -> None:
    """Add the embeddings of one part to the sum of their cell, for the photos listed in `slot`."""
    ids = table["photo_id"].to_pylist()
    rows = [i for i, photo in enumerate(ids) if photo in slot]
    vectors = float_rows(table[VECTOR], rows, dim)
    for i, vector in zip(rows, vectors, strict=True):  # several times faster than np.add.at
        sums[slot[ids[i]]] += vector
        counts[slot[ids[i]]] += 1


def cell_means(
    api: HubApi, fs: HubFs, ranked: pl.DataFrame, prefix: str, dim: int = DIM
) -> tuple[np.ndarray, np.ndarray]:
    """(cells, mean embedding of their photos) read from the embedding files under `prefix` in the Hub.

    `ranked` has one row per photo: photo_id (string) and h3_cell. Reads one part at a time.
    """
    cell_of = ranked["h3_cell"].cast(pl.UInt64).to_numpy()
    cells = np.unique(cell_of)
    slot = dict(zip(ranked["photo_id"].to_list(), np.searchsorted(cells, cell_of).tolist(), strict=True))
    sums = np.zeros((len(cells), dim), dtype=np.float64)
    counts = np.zeros(len(cells))
    paths = hub.list_files(api, prefix)
    for start in counted(range(0, len(paths), hub.READ_BATCH), "batches of embedding files averaged"):
        for table in hub.read_each(fs, paths[start : start + hub.READ_BATCH], ["photo_id", VECTOR]):
            _add_part(sums, counts, table, slot, dim)
    return cells, sums / np.maximum(counts, 1)[:, None]


def with_h3_cells(photos: pl.DataFrame) -> pl.DataFrame:
    """The photos (with lat, lon) and their H3 cell at CELL_RESOLUTION, `h3_cell`; no-coordinate photos go."""
    photos = photos.drop_nulls(["lat", "lon"])
    cells = [
        h3_int.latlng_to_cell(lat, lon, CELL_RESOLUTION)
        for lat, lon in zip(photos["lat"].to_list(), photos["lon"].to_list(), strict=True)
    ]
    return photos.with_columns(h3_cell=pl.Series(cells, dtype=pl.UInt64))


def platform_photos(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """One row per stored photo of a platform: photo_id, its H3 cell (CELL_RESOLUTION), its rank in it."""
    tables = reads.read_each(
        fs, hub.list_shards(api, source), ["photo_id", "lat", "lon", "status"], name=f"{source} shards read"
    )
    # A shard also has a row for each photo that its host refused.
    frames = [_EMPTY_PHOTOS, *(pl.DataFrame(table).filter(STORED).drop("status") for table in tables)]
    return with_h3_cells(pl.concat(frames)).select(
        "photo_id", "h3_cell", cell_rank=pl.int_range(pl.len()).over("h3_cell")
    )


def subset_maps(
    api: HubApi, fs: HubFs, name: str, *, photos: pl.DataFrame, prefix: str, label: str
) -> list[tuple[Path, str]]:
    """The counts map and the PCA map of one subset: (local file, Hub path) pairs.

    `photos` has photo_id, h3_cell (UInt64) and cell_rank; `prefix` is the folder of the subset's embeddings.
    """
    per_cell = photos.group_by("h3_cell").len().sort("h3_cell")
    counts = counts_map(
        per_cell["h3_cell"].to_numpy(),
        per_cell["len"].to_numpy().astype(float),
        ASSETS / f"photos_counts_{name}.png",
        label,
    )
    cells, means = cell_means(api, fs, photos, prefix)
    pca = pca_map(
        cells, means, ASSETS / f"photos_pca_{name}.png", label, per_cell["len"].to_numpy().astype(float)
    )
    return [(counts, layout.PHOTO_COUNTS.format(source=name)), (pca, layout.PHOTO_PCA.format(source=name))]


def landscape_uploads(api: HubApi, fs: HubFs, subset: pl.DataFrame) -> list[tuple[Path, str]]:
    """The maps of the landscape subset, as (local file, Hub path) pairs."""
    photos = unique_photos(subset).select(
        photo_id=pl.col("photo_id").cast(pl.String), lat=pl.col("latitude"), lon=pl.col("longitude")
    )
    return subset_maps(
        api, fs, LANDSCAPE, photos=with_h3_cells(photos), prefix=OUT_PREFIX, label=LANDSCAPE_LABEL
    )


def platform_uploads(api: HubApi, fs: HubFs, source: str) -> list[tuple[Path, str]]:
    """The maps of one platform, as (local file, Hub path) pairs."""
    photos = platform_photos(api, fs, source)
    return subset_maps(
        api, fs, source, photos=photos, prefix=f"embeddings/{source}/", label=f"the {source} photos"
    )


def subset_uploads(
    api: HubApi, fs: HubFs, subset: pl.DataFrame, platforms: tuple[str, ...] = PLATFORMS
) -> list[tuple[Path, str]]:
    """The maps of the landscape subset, then of each platform, as (local file, Hub path) pairs."""
    uploads = landscape_uploads(api, fs, subset)
    for source in platforms:
        uploads += platform_uploads(api, fs, source)
    return uploads


def main(*, source: str | None = None) -> None:
    """Draw the maps of one source, or of each subset, and commit them."""
    api, fs = hub.connect()
    path = hub.download_file(SUBSET_REPO, SUBSET_FILE, work_root() / "landscape")
    subset = pl.read_parquet(path, columns=SUBSET_COLUMNS)
    if source == LANDSCAPE:
        uploads = landscape_uploads(api, fs, subset)
    elif source:
        uploads = platform_uploads(api, fs, source)
    else:
        uploads = subset_uploads(api, fs, subset)
    hub.commit(api, uploads, [], f"Add the maps of {source or 'each subset'}")
