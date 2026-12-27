"""Location artifacts: photos whose coordinates or timestamp are wrong, coarse or odd, kept as flag columns.

Every check reads only the index (`lat`, `lon`, `captured_at`) and the Gemma captions, never the images. No
photo is dropped: each check is a boolean column of the `flags` table (see `shape.FLAGS_SCHEMA`).

- `bad_location`: the coordinates are wrong. Null Island (both within NULL_DEGREES of 0), one coordinate
  exactly 0 (the other axis was dropped), or a broken GPS track: two photos of one platform taken within
  JUMP_SECONDS of each other that share one coordinate (within SAME_DEGREES) while the other moves more than
  JUMP_DEGREES. No camera moves 5 km in 5 s; the Mapillary tracks of Yemen smeared over the Sahel are such.
  iNaturalist dates carry no time of day, so its photos get no track check, nor do those dated before the
  first photograph.
- `coarse_location`: both coordinates have at most COARSE_DECIMALS decimals (600 m or worse), or both are
  whole arcminutes (1.8 km), or one is a whole degree.
- `stacked_location`: at least STACK_MIN photos of the platform sit on exactly the same point (`pile`).
- `at_sea`: more than SEA_KM from the Natural Earth coast (`sea_km`; 0 on land).
- `aircraft_view`, `not_photo`: the caption says the photo was taken from an aircraft, or is not a photograph
  (a map, drawing, scan...). Null when the photo has no caption.
- `bad_timestamp`: `captured_at` is missing, unreadable, after the run, before the first
  photograph, or a camera default date.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos location  (see `shape.locate`)
"""

from __future__ import annotations

import json
from datetime import date
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common import pinned
from pampa_common.log import stage

from pampa_photos import hub, layout

if TYPE_CHECKING:
    from datetime import datetime
    from pathlib import Path

    from shapely import MultiPolygon, STRtree


KEYS = ["platform", "photo_id"]
NULL_DEGREES = 0.01
JUMP_SECONDS = 5
SAME_DEGREES = 0.002
JUMP_DEGREES = 0.05
COARSE_DECIMALS = 2
STACK_MIN = 10
SEA_KM = 20.0
KM_PER_DEGREE = 111.2
FULL_TURN = 360  # degrees of longitude
DEFAULT_DATES = ("1970-01-01", "1980-01-01", "2000-01-01", "1989-05-29")
# The year of Niépce's view from the window at Le Gras, the oldest surviving photograph: no photo is older.
FIRST_PHOTOGRAPH = date(1826, 1, 1)
# A UTC timestamp as the platforms write it, such as "2020-05-01T10:00:00Z" or "2020-05-01 10:00:00.5".
_UTC = r"^(\d{4}-\d\d-\d\d)[T ](\d\d:\d\d:\d\d)(?:\.\d+)?Z?$"
CAPTIONER = layout.GEMMA
AIRCRAFT_PHRASES = (
    r"(from|through) (an?|the) (airplane|aircraft|plane|airliner|jet)\b",
    r"(airplane|aircraft|plane|cabin|airliner) window",
    r"wing of (an?|the) (aircraft|airplane|plane|jet)",
    r"(aircraft|airplane|plane.?s?) wing",
    r"in-flight",
    r"above (a |the )?(layer of |sea of |blanket of )?clouds",
    r"cruising altitude",
)
AIRCRAFT = "|".join(AIRCRAFT_PHRASES)
KIND = r"(digital |scanned |historical |topographic |hand-drawn )?"
NOT_PHOTO_NOUN = (
    r"(map|screenshot|illustration|diagram|drawing|painting|document|poster|chart|artwork|logo|graphic)\b"
)
NOT_PHOTO_PHRASES = (
    r"^(this|the) (image|scene|picture)? ?(is|depicts|shows) (a |an )?" + KIND + NOT_PHOTO_NOUN,
    r"not a real-world photograph",
    r"is not real-world photography",
)
NOT_PHOTO = "|".join(NOT_PHOTO_PHRASES)
LAND_LAYERS = (  # each layer's file and its SHA-256
    (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_land.geojson",
        "1ac90796408bc6ad6911d69448485d3c4dbf2190370080368a09976e1c9f7416",
    ),
    (
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/v5.1.2/geojson/ne_10m_minor_islands.geojson",
        "8c933ca7a4760256bdc46408355706e39764b0fa01c160c28888b90b4faec29f",
    ),
)
COLUMNS = pl.Schema(
    {
        "bad_location": pl.Boolean,
        "coarse_location": pl.Boolean,
        "stacked_location": pl.Boolean,
        "at_sea": pl.Boolean,
        "aircraft_view": pl.Boolean,
        "not_photo": pl.Boolean,
        "bad_timestamp": pl.Boolean,
        "sea_km": pl.Float64,
        "pile": pl.Int32,
    }
)


def _near_multiple(values: pl.Expr, step: float) -> pl.Expr:
    """True where `values` is a whole multiple of `step` (to 1e-7 of a step)."""
    scaled = values / step
    return (scaled - scaled.round()).abs() < 1e-7  # noqa: PLR2004


def coarse(lat: pl.Expr, lon: pl.Expr) -> pl.Expr:
    """Few decimals on both axes, whole arcminutes on both, or a whole degree on one."""
    step = 10.0**-COARSE_DECIMALS
    return (
        (_near_multiple(lat, step) & _near_multiple(lon, step))
        | (_near_multiple(lat, 1 / 60) & _near_multiple(lon, 1 / 60))
        | _near_multiple(lat, 1.0)
        | _near_multiple(lon, 1.0)
    )


def null_or_zero(lat: pl.Expr, lon: pl.Expr) -> pl.Expr:
    """Null Island, or one coordinate exactly 0."""
    null_island = (lat.abs() < NULL_DEGREES) & (lon.abs() < NULL_DEGREES)
    return null_island | (lat == 0) | (lon == 0)


def seconds(captured_at: pl.Expr) -> pl.Expr:
    """Epoch seconds of a UTC timestamp with a time of day. Null without one, or before `FIRST_PHOTOGRAPH`."""
    written = captured_at.str.replace(_UTC, "$1 $2")
    read = written.str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False, time_zone="UTC")
    return pl.when(read.dt.date() >= FIRST_PHOTOGRAPH).then(read.dt.epoch("s"))


def jumps(seconds: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Photos (sorted by time) with a neighbour within JUMP_SECONDS keeping one axis and jumping the other."""
    flagged = np.zeros(len(seconds), dtype=bool)
    lag = 1
    while lag < len(seconds):
        close = np.flatnonzero(seconds[lag:] - seconds[:-lag] <= JUMP_SECONDS)
        if not close.size:
            break
        later = close + lag
        d_lat, d_lon = np.abs(lat[close] - lat[later]), np.abs(lon[close] - lon[later])
        d_lon = np.minimum(d_lon, FULL_TURN - d_lon)  # the short way, across the antimeridian or not
        jump = ((d_lat < SAME_DEGREES) & (d_lon > JUMP_DEGREES)) | (
            (d_lon < SAME_DEGREES) & (d_lat > JUMP_DEGREES)
        )
        flagged[close[jump]] = flagged[later[jump]] = True
        lag += 1
    return flagged


def track_jumps(photos: pl.DataFrame) -> pl.DataFrame:
    """KEYS of every photo flagged by `jumps`, platform by platform."""
    timed = photos.with_columns(t=seconds(pl.col("captured_at"))).drop_nulls("t").sort("platform", "t")
    flagged = [
        group.filter(
            pl.Series(jumps(group["t"].to_numpy(), group["lat"].to_numpy(), group["lon"].to_numpy()))
        )
        for _, group in timed.group_by("platform", maintain_order=True)
    ]
    empty = pl.DataFrame(schema=dict.fromkeys(KEYS, pl.String))
    return pl.concat([empty, *(f.select(KEYS) for f in flagged)])


def bad_timestamp(captured_at: pl.Expr, now: datetime) -> pl.Expr:
    """Missing, unreadable, later than `now`, before `FIRST_PHOTOGRAPH`, or a camera default date.

    It is judged on the date alone, which most platforms give with the time and iNaturalist without.
    """
    day = captured_at.str.slice(0, len("2000-01-01"))
    parsed = day.str.to_date("%Y-%m-%d", strict=False)
    possible = parsed.is_between(FIRST_PHOTOGRAPH, now.date())
    return parsed.is_null() | ~possible | day.is_in(DEFAULT_DATES)


def caption_flags(captions: pl.LazyFrame) -> pl.LazyFrame:
    """KEYS, `aircraft_view` and `not_photo` of each captioned photo of `captions` (KEYS and `caption`)."""
    text = pl.col("caption").str.to_lowercase()
    return captions.select(
        *KEYS, aircraft_view=text.str.contains(AIRCRAFT), not_photo=text.str.contains(NOT_PHOTO)
    )


def _coastline(land: MultiPolygon) -> STRtree:
    """The segments of the edges of ``land``, each on its own in the tree.

    The nearest one is found about 100 times faster than the nearest polygon, whose every edge has to be read.
    """
    import shapely

    corners, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(land)), return_index=True)
    joined = ring[:-1] == ring[1:]
    return shapely.STRtree(shapely.linestrings(np.stack([corners[:-1], corners[1:]], axis=1)[joined]))


def _coast_km(lat: np.ndarray, lon: np.ndarray, coasts: STRtree) -> np.ndarray:
    """Distance in km from each point off land to the nearest of `coasts` (`_coastline`), on a flat plane."""
    import shapely

    points = shapely.points(lon, lat)
    nearest = coasts.geometries[coasts.query_nearest(points, all_matches=False)[1]]
    ends = shapely.get_coordinates(shapely.shortest_line(points, nearest)).reshape(-1, 2, 2)
    d_lat = ends[:, 1, 1] - ends[:, 0, 1]
    d_lon = (ends[:, 1, 0] - ends[:, 0, 0]) * np.cos(np.radians(ends[:, 0, 1]))
    return np.hypot(d_lat, d_lon) * KM_PER_DEGREE


def sea_km(lat: np.ndarray, lon: np.ndarray, land: MultiPolygon) -> np.ndarray:
    """Distance in km from each point to the nearest land, 0 on land and NaN without coordinates.

    It is measured on a local flat plane. A point closer to ±180° than to the land on its side is also
    measured from the other side, a full turn away.
    """
    import shapely
    from pampa_common.countries import holding

    distance = np.where(np.isfinite(lat) & np.isfinite(lon), 0.0, np.nan)
    known = np.flatnonzero(distance == 0)
    # Each polygon on its own: two of them overlap in places, which the land as a whole counts as sea.
    held, _ = holding(shapely.points(lon[known], lat[known]), shapely.STRtree(shapely.get_parts(land)))
    off = np.delete(known, held)
    if off.size:
        coasts = _coastline(land)
        distance[off] = _coast_km(lat[off], lon[off], coasts)
        to_edge = (FULL_TURN / 2 - np.abs(lon[off])) * np.cos(np.radians(lat[off])) * KM_PER_DEGREE
        edge = off[to_edge < distance[off]]
        other_side = _coast_km(lat[edge], lon[edge] - np.copysign(FULL_TURN, lon[edge]), coasts)
        distance[edge] = np.minimum(distance[edge], other_side)
    return distance


@stage("land polygons")
def load_land(paths: list[Path]) -> MultiPolygon:
    """The polygons of GeoJSON files, as one multipolygon."""
    import shapely
    from shapely.geometry import shape

    polygons = [
        part
        for path in paths
        for feature in json.loads(path.read_text(encoding="utf-8"))["features"]
        for part in shapely.get_parts(shape(feature["geometry"]))
    ]
    return shapely.MultiPolygon(polygons)


@stage("location flags")
def location_flags(
    photos: pl.DataFrame, captioned: pl.DataFrame, land: MultiPolygon, now: datetime
) -> pl.DataFrame:
    """KEYS and COLUMNS of every photo of `photos` (KEYS, `lat`, `lon`, `captured_at`).

    `captioned` holds the `caption_flags` of the captioned photos.
    """
    lat, lon = pl.col("lat"), pl.col("lon")
    with stage("distance of each photo to the coast"):
        distance = sea_km(photos["lat"].to_numpy(), photos["lon"].to_numpy(), land)
    jumped = track_jumps(photos).with_columns(jumped=pl.lit(value=True))
    return (
        photos.with_columns(
            sea_km=pl.Series(distance).fill_nan(None),
            pile=pl.len().over("platform", lat.round(6), lon.round(6)).cast(pl.Int32),
        )
        .join(jumped, on=KEYS, how="left")
        .join(captioned, on=KEYS, how="left")
        .select(
            *KEYS,
            bad_location=null_or_zero(lat, lon) | pl.col("jumped").fill_null(value=False),
            coarse_location=coarse(lat, lon),
            stacked_location=pl.col("pile") >= STACK_MIN,
            at_sea=pl.col("sea_km") > SEA_KM,
            aircraft_view="aircraft_view",
            not_photo="not_photo",
            bad_timestamp=bad_timestamp(pl.col("captured_at"), now),
            sea_km="sea_km",
            pile="pile",
        )
        .cast(dict(COLUMNS))
    )


def stored_photos(index: Path) -> pl.DataFrame:
    """KEYS, `lat`, `lon` and `captured_at` of every stored photo of a local copy of `index/`."""
    return (
        pl.scan_parquet(index / "*.parquet")
        .filter(pl.col("status") == "ok")
        .select(*KEYS, "lat", "lon", "captured_at")
        .collect()
    )


@stage("flags of the captions")
def read_caption_flags(folder: Path) -> pl.DataFrame:
    """`caption_flags` of a local copy of one captioner's caption folder, streamed to hold no caption text."""
    captions = pl.scan_parquet(folder / "**/*.parquet").select(*KEYS, "caption")
    return caption_flags(captions).unique(KEYS).collect(engine="streaming")


def download_land(work: Path) -> list[Path]:
    """The pinned Natural Earth layers, downloaded once into `work`."""
    return [pinned.fetch(url, sha256, work) for url, sha256 in LAND_LAYERS]


def compute(work: Path, now: datetime) -> pl.DataFrame:
    """The location flags of every stored photo, from one download of the index and the captions."""
    local = hub.download_folders(["index", f"captions/{CAPTIONER}"], work / "location-hub", hub.head())
    photos = stored_photos(local / "index")
    captioned = read_caption_flags(local / "captions" / CAPTIONER)
    return location_flags(photos, captioned, load_land(download_land(work / "land")), now)
