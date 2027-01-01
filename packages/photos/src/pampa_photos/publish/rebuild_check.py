"""Make published columns again from the photos they come from, and compare them with a release.

`check` takes the first image shard of each platform. It runs on it the code that made the release, every step
that needs no GPU, and uploads nothing:

- the sizes and edge scores, from the images, and which photos are 360s
- the location flags, for every stored photo: two of them depend on the other photos
- the image vectors of a few photos, with the model itself on the processor
- the landscape scores, from the vectors
- the flags and the similarity of the captions, from the captions and their vectors
- the photos inside the Corpus polygons of one region

What is not made again: the captions and their vectors need a GPU, and the photos on the web change.

The model needs the `embed` group.
"""

from __future__ import annotations

import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, cast

import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import shapely
from pampa_common import clock, parquet, remote
from pampa_common.crosscheck import Check, changed, run
from pampa_common.hub import Hub
from pampa_common.log import counted
from pampa_common.marks import MIN_COSINE
from pampa_common.vectors import unit_rows

from pampa_photos import hub, layout
from pampa_photos.caption import caption_similarity
from pampa_photos.caption.caption_similarity import cosine, overlapping, similarity
from pampa_photos.curate import location, polygons, shape
from pampa_photos.embed import images, landscape_score
from pampa_photos.publish.crosscheck import FLAGS, INDEX, KEYS, POLYGONS, SCORES
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import date

CAPTIONS = f"captions/{location.CAPTIONER}"
CAPTION_VECTORS = {model: f"{caption_similarity.FOLDER}/{model}" for model in layout.CAPTION_MODELS}
BY_SHARD = (CAPTIONS, *CAPTION_VECTORS.values(), "embeddings")  # the tables read for the sample only
SHAPES = "shapes.parquet"
EMBEDDED = 20  # photos of a platform whose vectors are made again
# Between two landscape scores: the prompts are read on a processor here, not on a graphics card.
SCORE_CLOSE = 1e-4
CAPTION_FLAGS = ("aircraft_view", "not_photo")
MEASURED = ("width", "height", "edge_score")


# --- The published side ------------------------------------------------------------------------------------


def _save(rev: hub.Revision, dest: Path, path: str, shard: str) -> None:
    """Write the rows of `shard` in one file of the release to `path` in `dest` (only a pack has others)."""
    packed = Path(path).name != Path(shard).name
    where = ds.field("shard") == shard if packed else None
    parquet.save(dest / path, remote.read_table(hub.REPO, rev, path, where=where))


def _holding(shard: str, files: Sequence[str]) -> list[tuple[str, str]]:
    """Each file of the `BY_SHARD` tables that holds `shard` (`<source>/shard-NNNNN.parquet`), with it."""
    source, name = shard.split("/")
    found: list[tuple[str, str]] = []
    for folder in BY_SHARD:
        listed = [path.rpartition("/")[2] for path in files if path.startswith(f"{folder}/{source}/")]
        found += [(f"{folder}/{source}/{file}", shard) for file in overlapping(name, listed)]
    return found


def _first_shard(source: str, files: Sequence[str]) -> str:
    """The first image shard of `source`, as `<source>/shard-NNNNN.parquet`."""
    return min(path.removeprefix("data/") for path in files if path.startswith(f"data/{source}/"))


def fetch(rev: hub.Revision, dest: Path, sources: Sequence[str]) -> None:
    """Put in `dest` the first image shard of `sources`, its rows in the large tables, and the small ones."""
    files = Hub().list_repo_files(hub.REPO, revision=rev)
    shards = [_first_shard(source, files) for source in sources]
    hub.download_files([*(f"data/{shard}" for shard in shards), INDEX, FLAGS, SCORES, POLYGONS], dest, rev)
    rows = [row for shard in shards for row in _holding(shard, files)]
    with ThreadPoolExecutor(hub.READ_WORKERS) as pool:
        read = pool.map(lambda row: _save(rev, dest, *row), rows)
        list(counted(read, "tables read for the sample", total=len(rows)))


def fetch_shapes(region: str) -> pl.DataFrame:
    """The polygons of `region` that the `polygons` table can name, from the Corpus."""
    return remote.read_folder(
        polygons.CORPUS,
        Hub().revision(polygons.CORPUS, polygons.CORPUS_VERSION),
        "polygons/shapes",
        columns=["polygon_id", "area_m2", "geometry"],
        where=(ds.field("region") == region) & (ds.field("area_m2") <= polygons.MAX_AREA_M2),
    )


# --- The comparison ----------------------------------------------------------------------------------------


def _read(root: Path, pattern: str) -> pl.DataFrame:
    return pl.concat([pl.read_parquet(path) for path in sorted(root.glob(pattern))], how="diagonal_relaxed")


def _unlike(again: pl.DataFrame, published: pl.DataFrame) -> pl.DataFrame:
    """The photos of `again` that are not in `published` with the same values."""
    there = published.select(again.columns).join(again.select(KEYS), on=KEYS, how="semi")
    return changed(again.lazy(), there.lazy(), KEYS)


def _shards(root: Path) -> list[Path]:
    return sorted(root.glob("data/*/*.parquet"))


def sizes_broken(root: Path) -> pl.DataFrame:
    """The photos of the sample whose size or edge score is not the one of their image."""
    made = pl.concat(
        shape.check(pq.read_table(path), path.relative_to(root / "data").as_posix()) for path in _shards(root)
    )
    return _unlike(made.select(*KEYS, *MEASURED), _read(root, FLAGS))


def panoramas_broken(root: Path) -> pl.DataFrame:
    """The photos that the edge scores do not make a 360, or not, as published."""
    flags = _read(root, FLAGS).select(*KEYS, "edge_score", "is_360")
    return _unlike(shape.decide(flags), flags)


def _run_at(stored: pl.DataFrame, flags: pl.DataFrame) -> datetime:
    """A time at which the location flags can have been made: a date after the run was refused.

    It is that of the newest photo they accept. Today would do, until the date of a refused photo comes.
    """
    accepted = stored.join(flags.filter(~pl.col("bad_timestamp")), on=KEYS, how="semi")
    day = accepted["captured_at"].str.slice(0, len("2000-01-01")).str.to_date("%Y-%m-%d")
    newest = cast("date", day.max())  # pragma: no mutate (types only)
    return min(clock.now(), datetime.combine(newest, datetime.max.time(), tzinfo=UTC))


def location_broken(root: Path, *, work: Path) -> pl.DataFrame:
    """The stored photos whose location flags are not those of the index, the caption flags aside."""
    flags = _read(root, FLAGS).select(*KEYS, *location.COLUMNS).drop(CAPTION_FLAGS)
    stored = location.stored_photos(root / "index")
    land = location.load_land(location.download_land(work / "land"))
    none = pl.DataFrame(schema={**dict.fromkeys(KEYS, pl.String), **dict.fromkeys(CAPTION_FLAGS, pl.Boolean)})
    made = location.location_flags(stored, none, land, _run_at(stored, flags)).drop(CAPTION_FLAGS)
    return changed(made.lazy(), flags.lazy(), KEYS)


def caption_flags_broken(root: Path) -> pl.DataFrame:
    """The photos of the sample whose caption does not give their published flags."""
    made = location.caption_flags(_read(root, f"{CAPTIONS}/*/*.parquet").lazy()).collect()
    return _unlike(made, _read(root, FLAGS))


def similarity_broken(root: Path) -> pl.DataFrame:
    """The photos of the sample whose caption vectors do not give their published similarity."""
    vectors = (_read(root, f"{folder}/*/*.parquet") for folder in CAPTION_VECTORS.values())
    return _unlike(similarity(*vectors), _read(root, FLAGS))


def scores_broken(root: Path) -> pl.DataFrame:
    """The photos of the sample whose vector does not give their published landscape score."""
    vectors = pq.read_table(root / "embeddings", columns=["platform", "photo_id", VECTOR], partitioning=None)
    calibration = landscape_score.load_calibration(landscape_score.CALIBRATION_PATH)
    made, _ = landscape_score.score_shard(vectors, landscape_score.load_prompts(), calibration)
    score = landscape_score.SCORE
    both = pl.DataFrame(made).join(_read(root, SCORES), on=KEYS, how="left", suffix="_published")
    far = (pl.col(score) - pl.col(f"{score}_published")).abs() > SCORE_CLOSE
    return both.filter(far.fill_null(value=True))


def vectors_broken(root: Path) -> pl.DataFrame:
    """The first photos of each platform whose vector, made again, is far from the published one.

    The vectors of iNaturalist were not made from these images (`landscape_embeddings`).
    """
    encoder = images.SiglipEncoder()
    platforms = [path for path in _shards(root) if path.parent.name != layout.LANDSCAPE]
    made = pl.concat(
        pl.DataFrame(images.embed_table(encoder, pq.read_table(path).slice(0, EMBEDDED)))
        for path in counted(platforms, "platforms embedded")
    )
    both = made.join(_read(root, "embeddings/*/*.parquet"), on=KEYS, how="left", suffix="_published")
    array = pl.Array(pl.Float32, images.DIM)
    again, published = (
        unit_rows(both[name].cast(array).fill_null(pl.lit([0.0] * images.DIM, array)).to_numpy())
        for name in (VECTOR, f"{VECTOR}_published")
    )
    found = both.select(KEYS).with_columns(cosine=pl.Series(cosine(again, published)))
    return found.filter(pl.col("cosine") < MIN_COSINE)


def polygons_broken(root: Path, *, work: Path) -> pl.DataFrame:
    """The photos that are not in the polygons of the region as published."""
    photos = pl.scan_parquet(root / INDEX).filter(pl.col("status") == "ok")
    photos = photos.select(*KEYS, "shard", "lat", "lon").collect()
    points = shapely.points(photos["lon"].to_numpy(), photos["lat"].to_numpy())
    shapes = pl.read_parquet(work / SHAPES)
    published = _read(root, POLYGONS).join(shapes, on="polygon_id", how="semi")
    return changed(polygons.taken_in(photos, points, shapes).lazy(), published.lazy(), [*KEYS, "polygon_id"])


def checks(work: Path) -> tuple[Check, ...]:
    """What must hold in the folder that `fetch` filled, with the other inputs in `work`."""
    images_, vectors = "data/*/*.parquet", "embeddings/*/*.parquet"
    captions = tuple(f"{folder}/*/*.parquet" for folder in CAPTION_VECTORS.values())
    return (
        Check("the images give the published sizes and edge scores", (images_, FLAGS), sizes_broken),
        Check("the edge scores give the published 360s", (FLAGS,), panoramas_broken),
        Check(
            "the index gives the published location flags",
            (INDEX, FLAGS),
            partial(location_broken, work=work),
        ),
        Check(
            "the captions give the published flags", (f"{CAPTIONS}/*/*.parquet", FLAGS), caption_flags_broken
        ),
        Check("the caption vectors give the published similarity", (*captions, FLAGS), similarity_broken),
        Check("the image vectors give the published landscape scores", (vectors, SCORES), scores_broken),
        Check("the model gives the published image vectors", (images_, vectors), vectors_broken),
        Check(
            "the photos are in the published polygons",
            (INDEX, POLYGONS),
            partial(polygons_broken, work=work),
        ),
    )


def check(revision: str, work: Path, sources: Sequence[str], region: str) -> int:
    """Make the sample of `revision` again in `work` and compare it: how many checks failed."""
    release = work / "release"
    shutil.rmtree(release, ignore_errors=True)  # another release may have left its files there
    fetch(Hub().revision(hub.REPO, revision), release, sources)
    parquet.save(work / SHAPES, fetch_shapes(region))
    return run(release, checks(work))
