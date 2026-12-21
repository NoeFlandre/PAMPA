"""Mosaics of the landscape score: random photos of each score band, one mosaic per source, for the card.

The bands of a source are cut by its six thresholds (dataset/landscape_thresholds.json). They follow
NoeFlandre/inat-landscape-filtering: two bands below the lowest threshold show the photos the thresholds
remove, then one band between each pair of thresholds, and one band above the highest. Each row of a mosaic is
one band, the highest on top, with SAMPLE random openly licensed photos (fixed seed). Only photos with an
image in the dataset are drawn: for inaturalist, the stored photos of the landscape subset.

  preview  rows at fixed quantiles of each source's scores, to choose the thresholds by eye (not published)
  publish  one mosaic per source at its thresholds, uploaded to assets/ of the dataset

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos landscape-mosaic preview [--out DIR]
      HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos landscape-mosaic publish
"""

from __future__ import annotations

import math
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, cast

import matplotlib as mpl
import numpy as np
import polars as pl
from pampa_common.log import say
from PIL import Image, ImageDraw, ImageFont, ImageOps

from pampa_photos import attribution, embed, hub, layout
from pampa_photos.config import work_root
from pampa_photos.landscape_score import SCORE, SCORES_DIR, load_thresholds
from pampa_photos.schema import ALL_SOURCES

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import pyarrow as pa

    from pampa_photos.hub import HubApi, HubFs

PUBLISHED: tuple[str, ...] = ALL_SOURCES
INDEX_BATCH = 256  # index parts read at the same time
SAMPLE = 6  # photos per row
SEED = 0
BELOW = 2  # bands below the lowest threshold
PREVIEW_QUANTILES = (0.05, 0.25, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
PREVIEW_MIN_HALF_WINDOW = 10  # ranks on each side of a quantile
PREVIEW_WINDOW_DIVISOR = 500  # the window of a quantile spans about 1/500 of the photos of a source
READ_BATCH = 8  # image shards read at the same time
TILE = 240  # px, square
GAP = 6
MARGIN = 24  # white border around the mosaic
LABEL_WIDTH = 250  # the left border and the score labels, right-aligned
LABEL_PAD = 14  # between a label and its row
HEADER_HEIGHT = 136  # the title, the subtitle and the label column's heading
TITLE_SIZE = 34
TEXT_SIZE = 19
NOTE_SIZE = 15
INK = (30, 30, 30)
MUTED = (110, 110, 110)
EMPTY = (225, 225, 225)  # the colour of a missing photo's square
SUBTITLE = "Random openly licensed photos in each band of the landscape score, highest scores at the top"
LABEL_HEADING = "Landscape score"
JPEG_QUALITY = 90
TIMES = "\N{MULTIPLICATION SIGN}"
DASH = "\N{EN DASH}"
_SUPERSCRIPT = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
_PLAIN_FROM = 0.01  # numbers from this one up are written plainly, smaller ones as powers of ten

Band = tuple[float, float]
Row = tuple[str, np.ndarray]  # a label and the indices of its photos


def score_bands(thresholds: Sequence[float]) -> list[Band]:
    """The bands, lowest first.

    From zero to the lowest threshold in BELOW + 1 equal parts, then one band per threshold, and one band
    above the highest.

    The scores are sigmoids, never negative: the bottom edge is zero. Equal parts below the lowest threshold
    keep every band non-empty (the gap of the two lowest thresholds can go below zero).
    """
    edges = sorted(thresholds)
    below = [edges[0] * k / (BELOW + 1) for k in range(1, BELOW + 1)]
    points = [0.0, *below, *edges, math.inf]
    return list(pairwise(points))


def band_label(band: Band) -> str:
    """The label of a band, for example `0.1 DASH 0.2` (with an en dash), `< 0.1` or `≥ 0.5`."""
    lo, hi = band
    if lo == -math.inf:
        return f"< {_number(hi)}"
    if hi == math.inf:
        return f"≥ {_number(lo)}"
    return f"{_number(lo)} {DASH} {_number(hi)}"


def _number(value: float) -> str:
    """Two significant digits: plainly from 0.01 up (`0.045`), as a power of ten below (`4.5 TIMES 10⁻³`)."""
    if value == 0 or abs(value) >= _PLAIN_FROM:
        return f"{value:.2g}"
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} {TIMES} 10{str(int(exponent)).translate(_SUPERSCRIPT)}"


def band_members(scores: np.ndarray, bands: Sequence[Band]) -> list[np.ndarray]:
    """The indices of the photos of each band. A band includes its lower edge, not its upper one."""
    return [np.flatnonzero((scores >= lo) & (scores < hi)) for lo, hi in bands]


def quantile_rows(scores: np.ndarray) -> list[Row]:
    """The preview rows: the photos around each quantile of the scores, the highest quantile first."""
    count = len(scores)
    if count == 0:
        return [(f"p{q * 100:g}", np.array([], dtype=np.int64)) for q in PREVIEW_QUANTILES[::-1]]
    order = np.argsort(scores, kind="stable")
    half = max(PREVIEW_MIN_HALF_WINDOW, count // PREVIEW_WINDOW_DIVISOR)
    rows: list[Row] = []
    for q in PREVIEW_QUANTILES:
        centre = round(q * (count - 1))
        window = order[max(0, centre - half) : centre + half + 1]
        rows.append((f"p{q * 100:g}  {scores[order[centre]]:.3g}", window))
    return rows[::-1]


def sample(members: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Up to SAMPLE of the indices, chosen at random, in increasing order."""
    if len(members) == 0:
        return members
    return np.sort(rng.choice(members, size=min(SAMPLE, len(members)), replace=False))


def _tile(data: bytes) -> Image.Image | None:
    """The photo cut to a square of TILE px, or None when its bytes are not an image."""
    try:
        return ImageOps.fit(embed.decode(data), (TILE, TILE))
    except OSError:
        return None


_SCORE_SCHEMA = {"platform": pl.String, "photo_id": pl.String, SCORE: pl.Float64}


def read_scores(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """Every score of a source on the Hub: platform, photo_id and the landscape score."""
    tables = hub.read_each(fs, hub.list_files(api, f"{SCORES_DIR}/{source}/"))
    frames = [pl.DataFrame(t).select(list(_SCORE_SCHEMA)) for t in tables]
    return pl.concat(frames) if frames else pl.DataFrame(schema=_SCORE_SCHEMA)


def shown_photos(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """(platform, photo_id) of the photos of `source` that may be shown: stored, and openly licensed."""
    kept: list[pl.DataFrame] = []
    paths = hub.list_files(api, "index/")
    columns = ["platform", "photo_id", "status", "license"]
    for start in range(0, len(paths), INDEX_BATCH):
        tables = hub.read_each(fs, paths[start : start + INDEX_BATCH], columns)
        kept.extend(_open_stored(pl.DataFrame(table), source) for table in tables)
    return pl.concat(kept) if kept else pl.DataFrame(schema={"platform": pl.String, "photo_id": pl.String})


def _open_stored(index: pl.DataFrame, source: str) -> pl.DataFrame:
    """(platform, photo_id) of the stored, openly licensed photos of `source` in an index part."""
    stored = index.filter((pl.col("platform") == source) & (pl.col("status") == "ok"))
    shared = [raw for raw in stored["license"].unique().to_list() if attribution.is_open(raw)]
    return stored.filter(pl.col("license").is_in(shared)).select(["platform", "photo_id"])


def with_images(scored: pl.DataFrame, shown: pl.DataFrame) -> pl.DataFrame:
    """The scored photos that are in `shown` (platform, photo_id), in their order."""
    return scored.join(shown, on=["platform", "photo_id"], how="semi")


def shown_scores(api: HubApi, fs: HubFs, source: str) -> pl.DataFrame:
    """The scores of `source` of the photos that have an image: the only ones a mosaic can draw."""
    return with_images(read_scores(api, fs, source), shown_photos(api, fs, source))


def shard_of(api: HubApi, fs: HubFs, keys: pl.DataFrame) -> pl.DataFrame:
    """The keys (platform, photo_id) with the data shard that holds each photo, from the index on the Hub."""
    tables = hub.read_each(fs, hub.list_files(api, "index/"), ["platform", "photo_id", "shard"])
    index = (
        pl.concat([pl.DataFrame(t) for t in tables])
        .with_columns(pl.col("platform").cast(pl.String), pl.col("photo_id").cast(pl.String))
        .with_columns(pl.col("shard").cast(pl.String))
        .drop_nulls("shard")
        .unique(["platform", "photo_id"])
    )
    return keys.join(index, on=["platform", "photo_id"], how="left")


Key = tuple[str, str]  # platform, photo_id


def _wanted(located: pl.DataFrame) -> dict[str, set[Key]]:
    """The keys of `located` (platform, photo_id, shard) grouped by shard, leaving out those with no shard."""
    wanted: dict[str, set[Key]] = {}
    for platform, photo_id, shard in located.drop_nulls("shard").iter_rows():
        wanted.setdefault(shard, set()).add((platform, photo_id))
    return wanted


def _new_images(
    table: pa.Table, keep: set[Key], tiles: dict[Key, Image.Image]
) -> Iterator[tuple[Key, bytes]]:
    """The image bytes of the photos of `table` in `keep` that have no tile yet, read lazily."""
    for platform, photo_id, image in zip(
        table["platform"].to_pylist(),
        table["photo_id"].to_pylist(),
        table["image"].to_pylist(),
        strict=True,
    ):
        key = (platform, photo_id)
        if key in keep and key not in tiles and image is not None:
            tile = (key, image["bytes"])
            tile = (key, image["bytes"])
            yield cast("tuple[tuple[str, str], bytes]", tile)  # pragma: no mutate (types only)


def _add_tiles(tiles: dict[Key, Image.Image], table: pa.Table, keep: set[Key]) -> None:
    """Add the tiles of the photos of `table` in `keep`, skipping the bytes that are not an image."""
    for key, data in _new_images(table, keep, tiles):
        tile = _tile(data)
        if tile is not None:
            tiles[key] = tile


def tiles_of(fs: HubFs, located: pl.DataFrame) -> dict[Key, Image.Image]:
    """The TILE px images of the photos of `located` (platform, photo_id, shard), read one shard at a time."""
    wanted = _wanted(located)
    shards = sorted(wanted)
    tiles: dict[Key, Image.Image] = {}
    for start in range(0, len(shards), READ_BATCH):
        batch = shards[start : start + READ_BATCH]
        tables = hub.read_each(fs, [f"data/{s}" for s in batch], ["platform", "photo_id", "image"])
        for shard, table in zip(batch, tables, strict=True):
            _add_tiles(tiles, table, wanted[shard])
    return tiles


def _needed_keys(scored: pl.DataFrame, picks: Sequence[tuple[str, np.ndarray]]) -> pl.DataFrame:
    """The keys (platform, photo_id) of every picked index of `scored`, each once, in index order."""
    needed = sorted({int(i) for _, chosen in picks for i in chosen})
    platforms = scored["platform"].to_list()
    photo_ids = scored["photo_id"].to_list()
    return pl.DataFrame(
        {"platform": [platforms[i] for i in needed], "photo_id": [photo_ids[i] for i in needed]},
        schema={"platform": pl.String, "photo_id": pl.String},
    )


def _row_tiles(chosen: np.ndarray, keys: Sequence[Key], tiles: dict[Key, Image.Image]) -> list[Image.Image]:
    """The tiles of the chosen indices of `keys`, in their order, without the photos that have none."""
    return [tiles[keys[i]] for i in chosen if keys[i] in tiles]


def sampled_rows(
    api: HubApi, fs: HubFs, scored: pl.DataFrame, rows: Sequence[Row]
) -> list[tuple[str, list[Image.Image]]]:
    """Each row with the images of SAMPLE random photos of its indices (rows index into `scored`)."""
    rng = np.random.default_rng(SEED)
    picks = [(label, sample(members, rng)) for label, members in rows]
    tiles = tiles_of(fs, shard_of(api, fs, _needed_keys(scored, picks)))
    keys = list(zip(scored["platform"].to_list(), scored["photo_id"].to_list(), strict=True))
    return [(label, _row_tiles(chosen, keys, tiles)) for label, chosen in picks]


def _font(*, bold: bool, size: int) -> ImageFont.FreeTypeFont:
    """DejaVu Sans, shipped with matplotlib: it has every glyph of the labels (≥, DASH, TIMES, 10⁻³)."""
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path(mpl.get_data_path()) / "fonts" / "ttf" / name), size)


def draw(title: str, rows: Sequence[tuple[str, list[Image.Image]]], subtitle: str = SUBTITLE) -> Image.Image:
    """One row of SAMPLE tiles per band, the first row on top, with its label on the left, under a title."""
    width = LABEL_WIDTH + SAMPLE * (TILE + GAP) + MARGIN
    height = HEADER_HEIGHT + len(rows) * (TILE + GAP) + MARGIN
    canvas = Image.new("RGB", (width, height), "white")
    pen = ImageDraw.Draw(canvas)
    pen.text((MARGIN, MARGIN), title, fill=INK, font=_font(bold=True, size=TITLE_SIZE))
    pen.text((MARGIN, MARGIN + TITLE_SIZE + 12), subtitle, fill=MUTED, font=_font(bold=False, size=TEXT_SIZE))
    label_x = LABEL_WIDTH - LABEL_PAD
    pen.text(
        (label_x, HEADER_HEIGHT - 12),
        LABEL_HEADING,
        fill=MUTED,
        font=_font(bold=False, size=NOTE_SIZE),
        anchor="rs",
    )
    label_font = _font(bold=False, size=TEXT_SIZE)
    for r, (label, tiles) in enumerate(rows):
        top = HEADER_HEIGHT + r * (TILE + GAP)
        pen.text((label_x, top + TILE // 2), label, fill=INK, font=label_font, anchor="rm")
        for c in range(SAMPLE):
            left = LABEL_WIDTH + c * (TILE + GAP)
            if c < len(tiles):
                canvas.paste(tiles[c], (left, top))
            else:
                pen.rectangle((left, top, left + TILE - 1, top + TILE - 1), fill=EMPTY)
    return canvas


def title(source: str) -> str:
    """The title of a source's mosaic: the platform's name."""
    return attribution.PLATFORMS[source].name


def preview(api: HubApi, fs: HubFs, out: Path) -> list[Path]:
    """One preview per source, in rows at fixed quantiles of its scores. Nothing is uploaded."""
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for source in PUBLISHED:
        scored = shown_scores(api, fs, source)
        rows = quantile_rows(scored[SCORE].to_numpy())
        image = draw(
            title(source), sampled_rows(api, fs, scored, rows), "Photos around quantiles of the score"
        )
        path = out / f"preview_{source}.jpg"
        image.save(path, quality=JPEG_QUALITY)
        paths.append(path)
        say(f"{source}: preview written to {path}")
    return paths


def publish(
    api: HubApi,
    fs: HubFs,
    work: Path,
    thresholds: dict[str, tuple[float, ...]],
    sources: Sequence[str] | None = None,
) -> list[tuple[Path, str]]:
    """One mosaic per source (all of PUBLISHED by default) at its thresholds, highest band on top.

    Returns each file and repo path.
    """
    sources = PUBLISHED if sources is None else tuple(sources)
    return [_mosaic(api, fs, work, source, thresholds[source]) for source in sources]


def _mosaic(api: HubApi, fs: HubFs, work: Path, source: str, thresholds: Sequence[float]) -> tuple[Path, str]:
    """The mosaic of one source at its thresholds, written in `work`. Returns the file and its repo path."""
    scored = shown_scores(api, fs, source)
    bands = score_bands(thresholds)
    members = band_members(scored[SCORE].to_numpy(), bands)
    rows = [(band_label(b), m) for b, m in zip(bands, members, strict=True)]
    image = draw(title(source), sampled_rows(api, fs, scored, rows[::-1]))
    repo_path = layout.LANDSCAPE_MOSAIC.format(source=source)
    local = work / Path(repo_path).name
    local.parent.mkdir(parents=True, exist_ok=True)
    image.save(local, quality=JPEG_QUALITY)
    say(f"{source}: {len(scored)} scored photos, {len(bands)} bands")
    return local, repo_path


def preview_main(*, out: Path) -> None:
    """Write the quantile rows of the mosaic to the folder `out`."""
    api, fs = hub.connect()
    preview(api, fs, out)


def publish_main(*, source: str | None = None) -> None:
    """Draw the mosaics of the thresholds, of one source or all, and upload them to the dataset."""
    api, fs = hub.connect()
    sources = [source] if source else None
    files = publish(api, fs, work_root() / "mosaics", load_thresholds(), sources)
    names = ", ".join(PurePosixPath(repo).stem for _, repo in files)
    hub.commit(api, files, [], f"Add the landscape score mosaics of {names}")
