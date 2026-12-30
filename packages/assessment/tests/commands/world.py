"""The wider tiny Corpus the commands read: two languages, polygons, both land-cover maps, and photos.

Places lie on nine map tiles from the Loire to the Elbe, twelve per tile. Each place has two polygons, one
whose sentences are about land use and one whose are not. Each polygon has an English and a French sentence.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
import rasterio
import shapely
from corpus import parquet
from pampa_common import harrier
from pampa_common.digest import sha256_text
from rasterio.transform import from_origin
from rasterio.warp import transform
from rasterio.windows import Window
from rehearsal.inside import standins

from pampa_assessment import settings
from pampa_assessment.prepare import eunis, worldcover
from pampa_assessment.prepare.photos import caption_folder
from pampa_assessment.settings import CAPTIONERS
from tests.conftest import LEGEND_ROWS

if TYPE_CHECKING:
    from pathlib import Path

    from rehearsal.hub import FakeHub

TILES = tuple(product((45, 48, 51), (0, 3, 6)))  # the lower-left corners, (lat, lon)
SPOTS = tuple(product((0.4, 1.4, 2.4), (0.3, 1.0, 1.8, 2.6)))  # the places of each tile, from its corner
REGION = "testland"
TAG = "etag"  # the checksum of every tile, as the bucket gives it
PLACES = tuple((lat + north, lon + east) for (lat, lon), (north, east) in product(TILES, SPOTS))
LAND_USE = len(PLACES)  # the sentences about land use of each language
LIMIT = 100  # the texts of a run
SIDE = 0.001  # degrees, of a polygon
EUNIS_CODES = (0, 1000, 1101)
SHAPES = tuple(f"polygons/shapes/train-{part:05d}-of-00002.parquet" for part in range(2))


def sentences() -> pl.DataFrame:
    """The rows of `data/`, English first."""
    rows = []
    for language, translation in (("eng_Latn", "original"), ("fra_Latn", "nllb")):
        for polygon in range(2 * len(PLACES)):
            lat, lon = PLACES[polygon // 2]
            about = "Salt marsh and dunes" if polygon % 2 == 0 else "Opening hours"
            english = f"{about} of place {polygon}, {translation}."
            rows.append(
                {
                    "id": f"{language}-{polygon:04d}",
                    "text": english if translation == "original" else f"Phrase {polygon}.",
                    "translation": translation,
                    "text_en": english,
                    "translation_language": None if translation == "original" else language,
                    "polygon_ids": [f"way/{polygon}"],
                    "region": REGION,
                    "lat": lat,
                    "lon": lon,
                    "folder": f"data/website/{language}",
                }
            )
    return pl.DataFrame(rows, infer_schema_length=None)


def decisions() -> pl.DataFrame:
    """A labelling round's land-use decisions."""
    about = pl.col("text_en").str.contains("marsh")
    return sentences().select("id", decision=pl.when(about).then(pl.lit("yes")).otherwise(pl.lit("no")))


def polygons() -> pl.DataFrame:
    """The rows of `polygons/shapes/`: a small square on each place, the two of a place side by side."""
    rows = []
    for polygon in range(2 * len(PLACES)):
        lat, lon = PLACES[polygon // 2]
        west = lon + SIDE * (polygon % 2)
        square = shapely.to_wkb(shapely.box(west, lat, west + SIDE, lat + SIDE))
        rows.append(
            {"polygon_id": f"way/{polygon}", "lat": lat, "lon": lon, "geometry": square, "region": REGION}
        )
    return pl.DataFrame(rows)


def eunis_labels() -> pl.DataFrame:
    """The rows of `polygons/eunis/`: one habitat per polygon."""
    names = polygons().select("polygon_id")
    codes = [[EUNIS_CODES[polygon // 2 % len(EUNIS_CODES)]] for polygon in range(names.height)]
    return names.with_columns(
        eunis_code=pl.Series(codes, dtype=pl.List(pl.Int64)),
        eunis_shares=pl.lit([1.0], dtype=pl.List(pl.Float64)),
    )


def _vectors(key: str, texts: list[str]) -> bytes:
    made = np.stack([standins.vector(harrier.PROMPT + text, 1024) for text in texts])
    return parquet(pl.DataFrame({key: [sha256_text(text) for text in texts], "vector": pl.Series(made)}))


def files() -> dict[str, bytes]:
    """Every file of the tiny Corpus."""
    rows, shapes = sentences(), polygons()
    about = rows.filter(pl.col("text_en").str.contains("marsh"))
    english, french = (
        about.filter(pl.col("translation") == kind)["text_en"].to_list() for kind in ("original", "nllb")
    )
    return {
        **{
            f"{folder}/train-00000-of-00001.parquet": parquet(part.drop("folder"))
            for (folder,), part in rows.group_by("folder", maintain_order=True)
        },
        **{path: parquet(shapes[part::2]) for part, path in enumerate(SHAPES)},
        "polygons/eunis/train-00000-of-00001.parquet": parquet(eunis_labels()),
        **{path: parquet(decisions()) for path in settings.LABELLING_ROUNDS.values()},
        "embeddings/train-00000-of-00001.parquet": _vectors("text_sha256", english),
        "embeddings_en/train-00000-of-00001.parquet": _vectors("text_en_sha256", french),
    }


def publish(hub: FakeHub) -> None:
    """The Corpus at the revisions the code pins, and a results dataset with nothing in it."""
    hub.publish(
        settings.SOURCE_DATASET,
        files(),
        tags=(settings.SOURCE_DATASET_REVISION, settings.EMBEDDINGS_REVISION, settings.POLYGONS_REVISION),
    )
    hub.publish(settings.RESULTS_DATASET, {})


# --- What other sites serve ---------------------------------------------------------------------------------


def legend_csv() -> bytes:
    """EUNIS's legend, as Zenodo serves it."""
    rows = [{**row, "Label": row["EUNIS1"]} for row in LEGEND_ROWS]
    return pl.DataFrame(rows, infer_schema_length=None).write_csv().encode()


def worldcover_tile(path: Path) -> Path:
    """One full-size map tile, the same under all nine names: trees at one place, water at the next."""
    size, degrees = 36_000, 3
    with rasterio.open(
        path, "w", driver="GTiff", width=size, height=size, count=1, dtype="uint8", nodata=0,
        crs="EPSG:4326", transform=from_origin(0, degrees, degrees / size, degrees / size),
        compress="deflate", tiled=True, sparse_ok=True,
    ) as raster:  # fmt: skip
        for number, (north, east) in enumerate(SPOTS):
            row, column = raster.index(east, north)
            code = np.full((60, 60), (10, 80, 50)[number % 3], np.uint8)
            raster.write(code, 1, window=Window.from_slices((row - 30, row + 30), (column - 20, column + 40)))
    return path


def _tile_names() -> list[str]:
    return [f"v200/2021/map/ESA_WorldCover_10m_2021_v200_N{lat:02d}E{lon:03d}_Map.tif" for lat, lon in TILES]


def tiles_sha256() -> str:
    """The checksum of the listing of the tiles, as `pinned.objects` computes it."""
    return hashlib.sha256("".join(f"{name} {TAG} 1\n" for name in _tile_names()).encode()).hexdigest()


def tile_pages() -> dict[str, bytes]:
    """The listing of the WorldCover bucket by address, in two pages. The longer address comes first."""
    names = _tile_names()
    keys = [f"<Key>{name}</Key><ETag>&quot;{TAG}&quot;</ETag><Size>1</Size>" for name in names]
    first = f"{worldcover.BUCKET}/?list-type=2&prefix=v200%2F2021%2Fmap%2F"
    more = "<NextContinuationToken>more</NextContinuationToken>"
    return {
        f"{first}&continuation-token=more": "".join(keys[5:]).encode(),
        first: "".join([*keys[:5], more]).encode(),
    }


def eunis_map(path: Path) -> Path:
    """The habitat map of Europe around the places: its 100 m pixels in EPSG:3035."""
    lats, lons = (list(column) for column in zip(*PLACES, strict=True))
    xs, ys = transform("EPSG:4326", "EPSG:3035", lons, lats)
    west, north = min(xs) - 5_000, max(ys) + 5_000
    width, height = (
        round((high - low) / 100) + 100 for low, high in ((min(xs), max(xs)), (min(ys), max(ys)))
    )
    with rasterio.open(
        path, "w", driver="GTiff", width=width, height=height, count=1, dtype="uint16", nodata=65535,
        crs="EPSG:3035", transform=from_origin(west, north, 100, 100), compress="deflate", tiled=True,
        sparse_ok=True,
    ) as raster:  # fmt: skip
        for number, (x, y) in enumerate(zip(xs, ys, strict=True)):
            row, column = raster.index(x, y)
            code = np.full((8, 8), EUNIS_CODES[number % len(EUNIS_CODES)], np.uint16)
            raster.write(code, 1, window=Window.from_slices((row - 4, row + 4), (column - 4, column + 4)))
    return path


def eunis_archive(raster: Path) -> bytes:
    """The archive Zenodo serves the map in."""
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(raster, eunis.MAP_MEMBER)
    return archive.getvalue()


def photos(folder: Path) -> Path:
    """Shards of the photo dataset as the job lays them out: an index, and each model's captions."""
    folder.mkdir()
    keys = {"platform": ["flickr"] * len(PLACES), "photo_id": [str(number) for number in range(len(PLACES))]}
    lats, lons = (list(column) for column in zip(*PLACES, strict=True))
    status = ["ok"] * (len(PLACES) - 1) + ["gone"]
    index = pl.DataFrame({**keys, "lat": lats, "lon": lons, "status": status})
    index.write_parquet(folder / "index__flickr.parquet")
    for captioner in CAPTIONERS:
        captions = pl.DataFrame(
            {**keys, "caption": [f"{captioner} sees place {number}" for number in keys["photo_id"]]}
        ).with_columns(finish_reason=pl.lit("stop"))
        captions.write_parquet(folder / f"captions__{caption_folder(captioner)}__0.parquet")
    return folder
