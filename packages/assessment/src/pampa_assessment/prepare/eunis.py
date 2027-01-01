"""The EUNIS habitat shares of every corpus polygon, the corpus' ``polygons/eunis`` folder.

The map is the EUNIS wall-to-wall habitat map of Si-Moussi et al. (2025, Zenodo record 16985100): the most
likely EUNIS level-3 habitat of each 100 m pixel of Europe, in EPSG:3035. Each WGS84 polygon is projected to
the map's CRS and read whole (no coarser scale), so a polygon outside Europe gets ``bounding_box_no_overlap``.
On 3,000 polygons sampled from Corpus v4.0.2, this gives the published labels exactly.
"""

from __future__ import annotations

import zipfile
from typing import TYPE_CHECKING

from pampa_common import pinned

from pampa_assessment.chunks import map_chunks, parts
from pampa_assessment.prepare.labelling import NODATA, WGS84, Label, label_polygon, label_table

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    import polars as pl

MAP_URL = "https://zenodo.org/records/16985100/files/wall_to_wall.zip"
MAP_CHECKSUM = "md5:5fd268a6d0a644eaab33466598635578"  # the one Zenodo publishes
MAP_MEMBER = "wall_to_wall/eunis_dominant.tif"  # the top-1 habitat of each pixel
CORPUS_FOLDER = "polygons/eunis"


def names(legend: pl.DataFrame) -> dict[int, str]:
    """Each habitat code's label in the detailed legend, e.g. 8602 -> ``U62 - Mediterranean, ...``."""
    return dict(zip(legend["Code"].to_list(), legend["Label"].to_list(), strict=True))


def fetch_map(folder: Path) -> Path:
    """The pinned map in ``folder``, downloaded from Zenodo once."""
    raster = folder / MAP_MEMBER
    if not raster.is_file():
        archive = pinned.fetch(MAP_URL, MAP_CHECKSUM, folder)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extract(MAP_MEMBER, folder)
        archive.unlink()
    return raster


def label_polygons(wkbs: Sequence[bytes], raster_path: Path | str) -> list[Label]:
    """The label of each WGS84 polygon given as WKB, projected to the map's CRS."""
    import numpy as np
    import rasterio
    import shapely
    from rasterio.warp import transform

    with rasterio.open(raster_path) as src:

        def project(xy: np.ndarray) -> np.ndarray:
            return np.column_stack(transform(WGS84, src.crs, xy[:, 0], xy[:, 1]))

        return [
            label_polygon(shapely.transform(g, project), src, NODATA) for g in shapely.from_wkb(list(wkbs))
        ]


def _label_chunk(chunk: tuple[list[bytes], str]) -> list[Label]:
    wkbs, path = chunk
    return label_polygons(wkbs, path)


def label_corpus(
    shapes: pl.DataFrame, raster_path: Path | str, legend: Mapping[int, str], workers: int = 1
) -> pl.DataFrame:
    """Label the corpus' polygons (``polygon_id``, WKB ``geometry``), in their order, over ``workers``."""
    wkbs = shapes["geometry"].to_list()
    chunks = [(wkbs[part], str(raster_path)) for part in parts(len(wkbs), workers)]
    labels = map_chunks(_label_chunk, chunks, workers)
    return label_table(shapes["polygon_id"].to_list(), labels, "eunis", legend)
