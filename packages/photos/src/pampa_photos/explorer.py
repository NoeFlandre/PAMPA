"""The sample of photos behind the PAMPA photos explorer Space.

The Space cannot read single photos from the Hub (an image shard is one 40 MB row group), so it ships its own
sample: in each H3 cell the map shows, at every Detail size, the openly licensed photo of each platform with
the smallest hash, so every cell's panel has photos whatever the platform filter. Each has a small WebP
thumbnail, both captions, both caption embeddings and its landscape score. The map's counts and place means
cover every openly licensed photo instead. Built in steps from one pinned revision of the dataset, on
Grid'5000 CPU jobs:

    counts    photos per H3 cell and platform, over the whole dataset       -> <out>/counts.parquet
    means     the mean caption embedding per H3 cell and platform           -> <out>/means.parquet
    plan      the photos of the sample, one per platform of each shown cell -> <out>/plan.parquet
    thumbs    the thumbnails of the planned photos of a part of the shards  -> <out>/thumbs/part-NNNNN.parquet
    captions  both captions and both caption embeddings of the planned photos
              -> <out>/captions/<model>/ and <out>/caption_embeddings/<model>/, part-NNNNN.parquet per job
    assemble  the files the Space reads                                     -> <out>/space/
    publish   the sample, with a README, to explorer/ of the dataset, and the code of space/ to the Space,
              each as a pull request

`assemble` writes `photos.parquet` (one row per photo, in H3 cell order, with its captions and credit),
`thumbs.parquet` (the thumbnails, same order), `vectors-<model>.npy` (the caption embeddings, float16, same
order), `counts.parquet` (from `counts`) and `meta.json` (the revision and the counts); the step then adds
`means.parquet` (from `means`).

Only the image shards are read by name (`data/<platform>/shard-NNNNN.parquet`, from the `shard` column of
the index): the derived tables are read by folder and joined on platform and photo_id, whatever their files
are called.

Every step fits a computer with 16 GB of memory: what is too big to hold (the sums of the caption vectors, the
thumbnails) is computed and written a piece at a time (MEANS_GROUPS, THUMB_SHARDS, THUMB_ROWS).

`all` runs every step in one job, in this order (`--parts` thumbnail processes at once, and the captions
beside them). On Grid'5000:

    bash scripts/g5k/cpu_job.sh explorer all --revision <dataset commit> --workers 16
"""

from __future__ import annotations

import hashlib
import io
import json
import multiprocessing
import os
import shutil
from concurrent.futures import Executor, ProcessPoolExecutor
from dataclasses import dataclass
from itertools import batched
from pathlib import Path
from typing import TYPE_CHECKING

import h3
import numpy as np
import polars as pl
import pyarrow.parquet as pq
from huggingface_hub import SpaceHardware
from pampa_common import pinned
from pampa_common.files import replacing
from pampa_common.log import say
from pampa_common.world import EXPLORER_RESOLUTION, EXPLORER_RESOLUTIONS
from PIL import Image, UnidentifiedImageError

from pampa_photos import attribution, contracts, hub, layout, shards
from pampa_photos.config import work_root
from pampa_photos.schema import VECTOR

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator, Sequence

    from huggingface_hub import HfApi

    from pampa_photos.hub import HubFs

CELL_RESOLUTIONS = EXPLORER_RESOLUTIONS  # the Detail sizes of the map: the sample has a cell column for each
MIN_CELL_PHOTOS = 5  # the map leaves cells with fewer photos off (as the Space's corpus.MIN_CELL_PHOTOS)
CAPTION_DIMS = 1024  # the dimensions of a caption vector (Harrier)
RESOLUTION = EXPLORER_RESOLUTION  # the sample's `cell` column and the map's own detail
THUMB_SIDE = 384
THUMB_QUALITY = 70
INDEX_COLUMNS = ["platform", "photo_id", "lat", "lon", "license", "status", "shard"]
MODELS = layout.CAPTION_MODELS  # each model's files and columns are named by its alias
KEYS = ["platform", "photo_id"]
MEANS_GROUPS = 300_000  # sums of caption vectors in memory at once: 2.5 GB
THUMB_SHARDS = 64  # image shards whose thumbnails are written together
THUMB_ROWS = 100_000  # thumbnails put in the order of the sample at once: about 1.5 GB
ROW_GROUP = 80_000  # rows of a row group of a table written in pieces


def photo_id(platform: str, photo_id: str) -> str:
    """A photo's hash: the draw takes the smallest of these, an unbiased draw with no random seed."""
    return hashlib.sha256(f"{platform}/{photo_id}".encode()).hexdigest()


def covering(frame: pl.DataFrame, columns: Sequence[str], min_photos: int) -> pl.DataFrame:
    """In each cell the map shows, the photo with the smallest hash ``id`` of each of its platforms.

    ``columns`` are the cell columns, one per Detail size; a cell is shown with ``min_photos`` photos. So the
    panel of any cell on the map has a photo, whatever the Detail size and the platform filter.
    """
    shown = (
        (pl.len().over(column) >= min_photos) & (pl.col("id") == pl.col("id").min().over(column, "platform"))
        for column in columns
    )
    return frame.filter(pl.any_horizontal(shown))


def _cells(lat: pl.Series, lon: pl.Series, resolution: int = RESOLUTION) -> pl.Series:
    return pl.Series([h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat, lon, strict=True)])


def _open(index: pl.DataFrame) -> pl.DataFrame:
    """The stored, located and openly licensed photos of ``index``, each once."""
    rows = index.filter(
        (pl.col("status") == "ok") & pl.col("lat").is_not_null() & pl.col("lon").is_not_null()
    )
    return _licensed(rows).unique(KEYS)


def _licensed(rows: pl.DataFrame) -> pl.DataFrame:
    """The rows with an open license, with its name and link (the others are dropped)."""
    licenses = {
        raw: lic for raw in rows["license"].unique().to_list() if (lic := attribution.license_of(raw))
    }
    return rows.filter(pl.col("license").is_in(list(licenses))).with_columns(
        license_name=pl.col("license").replace_strict({raw: lic.name for raw, lic in licenses.items()}),
        license_url=pl.col("license").replace_strict({raw: lic.url for raw, lic in licenses.items()}),
    )


SOURCES_SCHEMA = {"platform": pl.String, "photo_id": pl.String, "author": pl.String, "page": pl.String}
LANDMARKS_ATTRIBUTION = "https://s3.amazonaws.com/google-landmark/metadata/train_attribution.csv"
LANDMARKS_ATTRIBUTION_SHA256 = "8f0ae5a36bb4123796903ba7e2defd9cae96ee3f0a183dcc3af9e7cf80712391"


def wikimedia_sources(csv: Path) -> pl.DataFrame:
    """Author and Commons page of each Wikimedia photo, from the attribution file of Google Landmarks v2."""
    rows = pl.read_csv(csv, columns=["id", "url", "author"], schema_overrides={"id": pl.String})
    return rows.select(
        platform=pl.lit("wikimedia"),
        photo_id="id",
        author="author",
        page=pl.col("url").str.replace(r"^http://", "https://"),
    )


def plan(index: pl.DataFrame, sources: pl.DataFrame | None = None) -> pl.DataFrame:
    """The photos of the sample, sorted by cell.

    They are stored, openly licensed and located: in each cell the map shows, at every Detail size, the
    smallest hash of each platform (`covering`), with its cell at each Detail size (`cell_column`).

    `sources` gives the author and page of photos the index lacks: platform, photo_id, author, page.
    """
    rows = _open(index)
    rows = rows.with_columns(
        id=pl.Series([photo_id(p, i) for p, i in rows.select(KEYS).iter_rows()]),
        **{cell_column(r): _cells(rows["lat"], rows["lon"], r) for r in CELL_RESOLUTIONS},
    )
    sample = covering(rows, [cell_column(r) for r in CELL_RESOLUTIONS], MIN_CELL_PHOTOS).drop("id")
    known = pl.DataFrame(schema=SOURCES_SCHEMA) if sources is None else sources
    return _credited(sample.join(known, on=KEYS, how="left")).sort("cell", "platform", "photo_id")


def _credited(sample: pl.DataFrame) -> pl.DataFrame:
    """``sample`` with each photo's credit line and, where ``page`` is missing, its source page."""
    keys = zip(sample["platform"], sample["photo_id"], sample["author"], strict=True)
    lines, pages = zip(
        *((attribution.credit(p, a), attribution.source_page(p, i)) for p, i, a in keys), strict=True
    )
    return sample.with_columns(
        credit=pl.Series(lines, dtype=pl.String),
        page=pl.col("page").fill_null(pl.Series(pages, dtype=pl.String)),
    ).drop("license", "status", "author")


def thumbnail(data: bytes) -> bytes | None:
    """A WebP copy whose longest side is at most THUMB_SIDE pixels, or None when the image does not open."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            small = image.convert("RGB")
    except (UnidentifiedImageError, OSError):
        return None
    small.thumbnail((THUMB_SIDE, THUMB_SIDE))
    out = io.BytesIO()
    small.save(out, "WEBP", quality=THUMB_QUALITY, method=6)
    return out.getvalue()


def vectors(keys: pl.DataFrame, table: pl.DataFrame) -> np.ndarray:
    """The embeddings of `table`, one row per row of `keys`, in that order, as float16."""
    joined = keys.join(table.select(*KEYS, VECTOR), on=KEYS, how="left", maintain_order="left")
    missing = joined[VECTOR].null_count()
    if missing:
        raise ValueError(f"{missing} of {keys.height} photos have no embedding")
    return joined[VECTOR].to_numpy().astype(np.float16)


# Reading the dataset at one revision. Derived tables (scores, captions, caption embeddings) are read whole
# folders at a time and joined on platform and photo_id, so any file layout of theirs works.


# Each read of a file on the Hub is one GET request. The Hub's quota is shared by every job of the account, so
# each process starts at most REQUESTS_PER_SECOND requests a second.
REQUESTS_PER_SECOND = float(os.environ.get("EXPLORER_REQUESTS_PER_SECOND", "10"))
_PACER = hub.Pacer(REQUESTS_PER_SECOND)


def read(path: str, columns: list[str], revision: hub.Revision) -> pl.DataFrame:
    """Some columns of one Parquet file of the dataset at `revision`, in one paced GET."""
    _PACER.wait()
    data = hub.fetch_bytes(path, revision=revision)
    return pl.DataFrame(pq.read_table(io.BytesIO(data), columns=columns))


def _matching(rows: pl.DataFrame, keys: pl.DataFrame) -> pl.DataFrame:
    """The `rows` of the `keys` photos, copied: a filter alone still holds the texts of every row."""
    kept = rows.join(keys, on=KEYS, how="semi", maintain_order="left")
    return pl.DataFrame(kept.to_arrow(compat_level=pl.CompatLevel.oldest()))


def read_matching(
    paths: list[str],
    columns: list[str],
    keys: pl.DataFrame,
    revision: hub.Revision,
    workers: int = hub.READ_WORKERS,
) -> pl.DataFrame:
    """The rows of `keys` found in the files: their KEYS and `columns`, whatever the files are named.

    Each file is filtered as soon as it is read, so only the matching rows stay in memory.
    """

    def one(path: str) -> pl.DataFrame:
        return _matching(read(path, [*KEYS, *columns], revision), keys)

    return pl.concat(hub.each(paths, one, workers), how="vertical_relaxed")


def _under(files: list[str], folder: str) -> list[str]:
    return sorted(p for p in files if p.startswith(folder))


def build_plan(
    fs: HubFs,
    files: list[str],
    revision: hub.Revision,
    sources: pl.DataFrame | None = None,
    workers: int = hub.READ_WORKERS,
) -> pl.DataFrame:
    """The plan of the dataset at `revision` (whose files are `files`), with each photo's landscape score."""
    tables = hub.read_each(fs, _under(files, "index/"), INDEX_COLUMNS, workers, revision)
    sample = plan(pl.concat(map(pl.DataFrame, tables), how="vertical_relaxed"), sources=sources)
    keys = sample.select(KEYS)
    scores = read_matching(_under(files, "scores/"), ["score_landscape"], keys, revision, workers)
    return sample.join(scores.unique(KEYS), on=KEYS, how="left", maintain_order="left")


def cell_counts(index: pl.DataFrame, resolutions: Sequence[int] = CELL_RESOLUTIONS) -> pl.DataFrame:
    """Photos per cell and platform, at each resolution, over every openly licensed, located, stored photo.

    Columns: ``resolution``, ``cell``, ``platform``, ``photos``.
    """
    rows = _open(index).select("platform", "lat", "lon")
    lat, lon = rows["lat"].to_list(), rows["lon"].to_list()
    frames = []
    for resolution in resolutions:
        cells = pl.Series(
            [h3.latlng_to_cell(a, b, resolution) for a, b in zip(lat, lon, strict=True)], dtype=pl.String
        )
        frames.append(
            rows.select("platform")
            .with_columns(cell=cells, resolution=pl.lit(resolution, pl.UInt8))
            .group_by("resolution", "cell", "platform")
            .agg(photos=pl.len())
        )
    return pl.concat(frames)


def shard_thumbs(shard: str, wanted: pl.DataFrame, revision: hub.Revision) -> pl.DataFrame:
    """The thumbnails of the `wanted` photos of one image shard (platform, photo_id, thumb)."""
    photos = read(f"data/{shard}", [*KEYS, "image"], revision).join(wanted.select(KEYS), on=KEYS)
    thumbs = [thumbnail(image["bytes"]) for image in photos["image"].to_list()]
    return photos.select(KEYS).with_columns(thumb=pl.Series(thumbs, dtype=pl.Binary)).drop_nulls("thumb")


def _every(paths: list[str], part: tuple[int, int]) -> list[str]:
    """The files of one part: every n-th file of the sorted list, so the parts read each file once."""
    number, parts = part
    return [p for k, p in enumerate(sorted(paths)) if k % parts == number]


def caption_folders() -> list[tuple[str, str]]:
    """The folders of the captions and of their embeddings of each model, with the column each holds."""
    return [
        (f"{folder}/{model}", column)
        for model in MODELS
        for folder, column in (("captions", "caption"), ("caption_embeddings", VECTOR))
    ]


def run_captions(files: list[str], keys: pl.DataFrame, part: tuple[int, int], options: Options) -> None:
    """The captions and caption embeddings of the `keys` photos held by the files of `part`.

    Each folder of `caption_folders` is split between the parts, and has a file of its own per part in
    the work folder, so only one is in memory at a time. A part without files writes nothing, and a file
    already written is not read again.
    """
    for folder, column in caption_folders():
        target = options.out / folder / f"part-{part[0]:05d}.parquet"
        paths = _every(_under(files, f"{folder}/"), part)
        if paths and not target.exists():
            _write(read_matching(paths, [column], keys, options.revision, options.workers), target)


def _write(frame: pl.DataFrame, path: Path) -> Path:
    return _write_pieces([frame], path)


def _write_pieces(frames: Iterable[pl.DataFrame], path: Path) -> Path:
    """The rows of `frames` as one Parquet file, one frame in memory at a time.

    `frames` holds at least one. The file appears once every row is in it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tables = (frame.to_arrow(compat_level=pl.CompatLevel.oldest()) for frame in frames)
    table = next(tables)
    with replacing(path) as temporary, pq.ParquetWriter(temporary, table.schema, compression="zstd") as file:
        while table is not None:
            file.write_table(table, row_group_size=ROW_GROUP)
            table = None  # freed before the next one is made
            table = next(tables, None)
    return path


def _part_shards(plan_frame: pl.DataFrame, part: tuple[int, int]) -> list[str]:
    """The image shards of `part` that hold a planned photo, in order."""
    names = sorted(plan_frame["shard"].unique().to_list())
    return [name for name in names if shards.in_part(name.rsplit("/", 1)[-1], part)]


def run_thumbs(
    plan_frame: pl.DataFrame,
    part: tuple[int, int],
    revision: hub.Revision,
    out: Path,
    workers: int = hub.READ_WORKERS,
) -> Path | None:
    """The thumbnails of the planned photos of the image shards in `part`, as one Parquet file.

    `workers` shards are read at once. A part without planned photos writes nothing and returns None.
    A part whose file exists is already done and is not read again, so a rerun resumes where it stopped.
    """
    target = out / "thumbs" / f"part-{part[0]:05d}.parquet"
    if target.exists():
        return target
    todo = _part_shards(plan_frame, part)
    if not todo:
        return None

    def one(shard: str) -> pl.DataFrame:
        wanted = plan_frame.filter(pl.col("shard") == shard)
        return shard_thumbs(shard, wanted, revision)

    batches = map(list, batched(todo, THUMB_SHARDS, strict=False))
    return _write_pieces((pl.concat(hub.each(batch, one, workers)) for batch in batches), target)


def uncovered(
    photos: pl.DataFrame, counts: pl.DataFrame, resolutions: Sequence[int] = CELL_RESOLUTIONS
) -> int:
    """How many platforms of cells the map shows have no photo in ``photos``, over every Detail size.

    ``counts`` is `cell_counts`. A planned photo left out by `assemble` can leave a platform of its cell bare.
    """
    missing = 0
    for resolution in resolutions:
        rows = counts.filter(pl.col("resolution") == resolution)
        shown = rows.filter(pl.col("photos").sum().over("cell") >= MIN_CELL_PHOTOS).select("cell", "platform")
        sampled = photos.select(pl.col(cell_column(resolution)).alias("cell"), "platform")
        missing += shown.join(sampled, on=["cell", "platform"], how="anti").height
    return missing


def _parts(folder: Path, column: str) -> Iterator[pl.DataFrame]:
    """KEYS and `column` of the photos that have a value, one part of `folder` at a time."""
    for path in sorted(folder.glob("*.parquet")):
        yield pl.read_parquet(path, columns=[*KEYS, column]).drop_nulls(column)


def _values(keys: pl.DataFrame, folder: Path, column: str) -> pl.DataFrame:
    """KEYS and `column` of each of `keys`, in that order, from the parts of `folder`."""
    found = pl.concat(_matching(part, keys) for part in _parts(folder, column))
    first = found.unique(KEYS, keep="first", maintain_order=True)
    return keys.join(first, on=KEYS, how="left", maintain_order="left")


def _complete(photos: pl.DataFrame, work: Path) -> pl.DataFrame:
    """The planned `photos` with a thumbnail, and both captions with their embeddings, in order."""
    for folder, column in [("thumbs", "thumb"), *caption_folders()]:
        found = pl.concat(part.select(KEYS) for part in _parts(work / folder, column))
        photos = photos.join(found, on=KEYS, how="semi", maintain_order="left")
    return photos


def assemble(work: Path, revision: hub.Revision) -> dict[str, int]:
    """The files of the Space, in `work`/space, from what the steps before left in `work`.

    A planned photo without its thumbnail, a caption or a caption embedding is left out; ``uncovered`` counts
    the platforms of shown cells it leaves without a photo.
    """
    out = work / "space"
    plan_frame, counts = (pl.read_parquet(work / f"{name}.parquet") for name in ("plan", "counts"))
    photos = _complete(plan_frame, work)
    keys = photos.select(KEYS)
    thumbs = (_values(some, work / "thumbs", "thumb") for some in keys.iter_slices(THUMB_ROWS))
    _write_pieces(thumbs, out / "thumbs.parquet")
    _write(counts, out / "counts.parquet")
    for model in MODELS:
        embeddings = _values(keys, work / "caption_embeddings" / model, VECTOR)
        np.save(out / f"vectors-{model}.npy", vectors(keys, embeddings))
        captions = _values(keys, work / "captions" / model, "caption")["caption"]
        photos = photos.with_columns(captions.alias(f"caption_{model}"))
    _write(photos.drop("shard"), out / "photos.parquet")
    totals = {"planned": plan_frame.height, "photos": photos.height, "uncovered": uncovered(photos, counts)}
    platforms = dict(photos.group_by("platform").len().sort("platform").iter_rows())
    meta = {"dataset": hub.REPO, "revision": revision, **totals, "platforms": platforms}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    shutil.copyfile(work / "means.parquet", out / "means.parquet")
    return totals


SPACE = "NoeFlandre/PAMPA-Photos-Explorer"
SAMPLE_REPO = hub.REPO
SAMPLE_FOLDER = "explorer"  # the sample is this folder of the dataset


@dataclass(frozen=True)
class Options:
    """The options of an explorer build, shared by its steps (`pampa-photos explorer --help`)."""

    revision: hub.Revision  # the commit of the dataset to read
    out: Path  # the work folder shared by the steps
    part: tuple[int, int] = (0, 1)  # this job's part of the shards
    workers: int = hub.READ_WORKERS  # files read at once
    parts: int = 8  # `all`: thumbnail processes at once
    space: str = SPACE  # `publish`: the Space to update
    sample_repo: str = SAMPLE_REPO  # `publish`: the dataset repo of the sample
    code_only: bool = False  # `publish`: send the code, not the sample


SPACE_HARDWARE = SpaceHardware.ZERO_A10G
SPACE_CODE = Path("space")  # relative to the checkout the command runs in, like dataset/
# The files of the Space that come from space/ in this repository (its tests and tooling stay here).
SPACE_FILES = ["README.md", "app.py", "requirements.txt", "photos_explorer/**", "explorer_base/**"]
BYTECODE = ["**/__pycache__/**", "*.pyc"]
SAMPLE_CARD = """# Photos Explorer data

What the [PAMPA Photos Explorer](https://huggingface.co/spaces/{space}) Space reads, from
[this dataset](https://huggingface.co/datasets/{dataset}) at revision `{revision}`: a sample of
{photos:,} openly licensed photos, one per platform in each [H3](https://h3geo.org) cell the map
shows at every Detail size (resolutions 2 to 6), and counts and mean caption embeddings per cell over every
openly licensed photo.

* `photos.parquet`: one row per photo, in H3 cell order, with its place, captions, landscape score and credit.
* `thumbs.parquet`: a small WebP thumbnail of each photo, in the same order.
* `vectors-gemma4.npy` and `vectors-lfm3_vl.npy`: the embeddings of each photo's two captions, float16, in
  the same order.
* `counts.parquet`: photos per H3 cell and platform, over the whole dataset.
* `means.parquet`: the mean caption embedding per H3 cell and platform, over the whole dataset.
* `meta.json`: the dataset revision and the counts.

Each photo keeps the license and credit of its source; see the dataset card.
"""


def publish(
    api: HfApi,
    code: Path,
    sample: Path | None,
    space: str,
    revision: hub.Revision,
    *,
    sample_repo: str = SAMPLE_REPO,
) -> list[str]:
    """Open a pull request for the sample with a README, if given, and one for the code of the Space.

    Returns their URLs, in the order to merge them. The Space reads the sample at the commit
    ``SAMPLE_REVISION`` of its app.py, so it shows a new sample only once that commit is updated.

    The sample is too big for a Space (1 GB), so it goes to SAMPLE_FOLDER of SAMPLE_REPO (this dataset), and
    the Space downloads that folder at startup. An older sample's tables that this one lacks are deleted.
    The Space is created on the first run, public, with the Gradio SDK, on ZeroGPU.
    A sample whose tables break their data contract (``contracts.enforce``) stops it before anything is sent.
    """
    sent = [] if sample is None else [_send_sample(api, sample, space, revision, sample_repo)]
    return [*sent, _send_code(api, code, space)]


def _send_sample(api: HfApi, sample: Path, space: str, revision: hub.Revision, sample_repo: str) -> str:
    contracts.enforce(sample.rglob("*.parquet"))
    meta = json.loads((sample / "meta.json").read_text())
    (sample / "README.md").write_text(
        SAMPLE_CARD.format(
            space=space, dataset=hub.REPO, revision=meta["revision"][:7], photos=meta["photos"]
        )
    )
    info = api.upload_folder(
        repo_id=sample_repo,
        repo_type="dataset",
        folder_path=sample,
        path_in_repo=SAMPLE_FOLDER,
        delete_patterns=["*.parquet", "*.npy"],
        commit_message=f"{SAMPLE_FOLDER}/: Space sample of the dataset at {revision}",
        create_pr=True,
    )
    return str(info.pr_url)


def _send_code(api: HfApi, code: Path, space: str) -> str:
    api.create_repo(
        space, repo_type="space", space_sdk="gradio", space_hardware=SPACE_HARDWARE, exist_ok=True
    )
    info = api.upload_folder(
        repo_id=space,
        repo_type="space",
        folder_path=code,
        allow_patterns=SPACE_FILES,
        delete_patterns=SPACE_FILES,
        ignore_patterns=BYTECODE,
        commit_message="Code from PAMPA packages/photos/space",
        create_pr=True,
    )
    return str(info.pr_url)


def _files(api: HfApi, options: Options) -> list[str]:
    return api.list_repo_files(hub.REPO, repo_type="dataset", revision=options.revision)


def cell_groups(
    photo_cells: pl.DataFrame, resolutions: Sequence[int] = CELL_RESOLUTIONS
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(groups, photos): every resolution, cell and platform with photos, sorted, and each photo's groups.

    ``photo_cells`` has KEYS and a column per resolution (``cell_column``), one row per photo. ``photos`` has
    KEYS and a column per resolution, named by it: the row of the photo's group in ``groups``.
    """
    groups, photos, first = [], photo_cells.select(KEYS), 0
    for resolution in resolutions:
        cells = photo_cells.select("platform", cell=cell_column(resolution))
        found = cells.select("cell", "platform").unique().sort("cell", "platform")
        rows = cells.join(
            found.with_row_index("row", offset=first),
            on=["cell", "platform"],
            how="left",
            maintain_order="left",
        )
        photos = photos.with_columns(rows["row"].alias(str(resolution)))
        groups.append(found.select(pl.lit(resolution, pl.UInt8).alias("resolution"), "cell", "platform"))
        first += found.height
    return pl.concat(groups), photos


class CellMeans:
    """The sums of the unit caption vectors of some groups of ``cell_groups``, added file by file.

    ``groups`` are the consecutive groups summed, the first being row ``first`` of all of them.
    """

    def __init__(self, groups: pl.DataFrame, photos: pl.DataFrame, dims: int, first: int = 0) -> None:
        self.groups = groups
        self.resolutions = [str(r) for r in groups["resolution"].unique(maintain_order=True)]
        self.dims = dims
        self.first = first
        self.photos = photos.select(*KEYS, *self.resolutions).filter(
            pl.any_horizontal(pl.lit(value=False), *map(self._mine, self.resolutions))
        )
        self.sums = np.zeros((groups.height, dims))
        self.counts = np.zeros(groups.height, dtype=np.int64)

    def _mine(self, resolution: str) -> pl.Expr:
        return pl.col(resolution).is_between(self.first, self.first + self.groups.height, closed="left")

    def add(self, embeddings: pl.DataFrame) -> None:
        """Add a batch of caption vectors (KEYS and ``vector``), skipping photos of no group summed here."""
        joined = embeddings.join(self.photos, on=KEYS, how="inner", maintain_order="left")
        vectors = joined[VECTOR].to_numpy().astype(np.float64)
        vectors /= np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-12)
        for resolution in self.resolutions:
            mine = np.flatnonzero(joined.select(self._mine(resolution)).to_series().to_numpy())
            rows = joined[resolution].to_numpy()[mine].astype(np.int64) - self.first
            for row, photo in zip(rows.tolist(), mine.tolist(), strict=True):  # 5 times faster than np.add.at
                self.sums[row] += vectors[photo]
            self.counts += np.bincount(rows, minlength=self.groups.height)

    def frame(self) -> pl.DataFrame:
        """One row per resolution, cell and platform with photos.

        Columns: ``resolution``, ``cell``, ``platform``, ``photos`` and ``vector``, the mean of their unit
        caption vectors. The mean is not brought back to unit length, so the rows of a cell's platforms pool,
        weighted by ``photos``, into the mean of any set of its platforms.
        """
        means = np.empty(self.sums.shape, dtype=np.float32)
        np.divide(self.sums, np.maximum(self.counts, 1)[:, None], out=means, casting="same_kind")
        return self.groups.with_columns(
            photos=pl.Series(self.counts, dtype=pl.Int64),
            vector=pl.Series(means, dtype=pl.Array(pl.Float32, self.dims)).arr.to_list(),
        ).filter(pl.col("photos") > 0)


def cell_column(resolution: int) -> str:
    """The column of the photo's cell at ``resolution``: ``cell`` for the sample's own size."""
    return "cell" if resolution == RESOLUTION else f"cell_r{resolution}"


def photo_cells(index: pl.DataFrame, resolutions: Sequence[int] = CELL_RESOLUTIONS) -> pl.DataFrame:
    """Every open, located, stored photo: its key and its cell at each resolution (``cell_column``)."""
    rows = _open(index)
    cells = {cell_column(r): _cells(rows["lat"], rows["lon"], r) for r in resolutions}
    return rows.select(KEYS).with_columns(**cells)


def _means_of(paths: list[Path], means: CellMeans) -> pl.DataFrame:
    for path in paths:
        means.add(pl.read_parquet(path, columns=[*KEYS, VECTOR]))
    return means.frame()


def local_means(
    folder: Path, dims: int = CAPTION_DIMS, resolutions: Sequence[int] = CELL_RESOLUTIONS
) -> Iterator[pl.DataFrame]:
    """The ``CellMeans`` frames of a local copy of the dataset's ``index/`` and ``caption_embeddings/``.

    The sums of every group do not fit in memory, so each frame covers MEANS_GROUPS of them, in order, and
    reads the caption vectors again, a file at a time. The means are the same as in one go.
    """
    index = pl.concat(
        [pl.read_parquet(p, columns=INDEX_COLUMNS) for p in sorted((folder / "index").glob("*.parquet"))],
        how="vertical_relaxed",
    )
    groups, photos = cell_groups(photo_cells(index, resolutions), resolutions)
    del index
    paths = sorted((folder / "caption_embeddings").rglob("*.parquet"))
    for first in range(0, groups.height, MEANS_GROUPS):
        yield _means_of(paths, CellMeans(groups[first : first + MEANS_GROUPS], photos, dims, first))


def _means(_api: HfApi, _fs: HubFs, options: Options, _part: tuple[int, int]) -> None:
    # The caption embeddings (about 35 GB) are downloaded once to the node's work folder, then read there.
    local = hub.download_folders(["index", "caption_embeddings"], work_root() / "means-hub", options.revision)
    _write_pieces(local_means(local), options.out / "means.parquet")
    shutil.rmtree(local)


def _counts(api: HfApi, fs: HubFs, options: Options, _part: tuple[int, int]) -> None:
    tables = hub.read_each(
        fs, _under(_files(api, options), "index/"), INDEX_COLUMNS, options.workers, options.revision
    )
    _write(
        cell_counts(pl.concat(map(pl.DataFrame, tables), how="vertical_relaxed")),
        options.out / "counts.parquet",
    )


def _plan(api: HfApi, fs: HubFs, options: Options, _part: tuple[int, int]) -> None:
    sample = build_plan(
        fs,
        _files(api, options),
        options.revision,
        wikimedia_sources(
            pinned.fetch(LANDMARKS_ATTRIBUTION, LANDMARKS_ATTRIBUTION_SHA256, work_root() / "gldv2")
        ),
        options.workers,
    )
    _write(sample, options.out / "plan.parquet")


def _thumbs(_api: HfApi, _fs: HubFs, options: Options, part: tuple[int, int]) -> None:
    run_thumbs(
        pl.read_parquet(options.out / "plan.parquet"), part, options.revision, options.out, options.workers
    )


def _captions(api: HfApi, _fs: HubFs, options: Options, part: tuple[int, int]) -> None:
    keys = pl.read_parquet(options.out / "plan.parquet").select(KEYS)
    run_captions(_files(api, options), keys, part, options)


def _assemble(_api: HfApi, _fs: HubFs, options: Options, _part: tuple[int, int]) -> None:
    say(json.dumps(assemble(options.out, options.revision)))


def _publish(api: HfApi, _fs: HubFs, options: Options, _part: tuple[int, int]) -> None:
    urls = publish(
        api,
        SPACE_CODE,
        None if options.code_only else options.out / "space",
        options.space,
        options.revision,
        sample_repo=options.sample_repo,
    )
    say(f"Pull requests to merge, in this order: {', '.join(urls)}")
    if not options.code_only:
        say(
            "To show the new sample, set SAMPLE_REVISION in space/app.py to the commit of the merged sample, "
            "then run publish --code-only."
        )


STEPS = {
    "counts": _counts,
    "means": _means,
    "plan": _plan,
    "thumbs": _thumbs,
    "captions": _captions,
    "assemble": _assemble,
    "publish": _publish,
}


FIRST = ("counts", "means", "plan")  # what `all` runs before the thumbnails and captions, in order
LAST = ("assemble", "publish")  # and after them


def process_pool(workers: int) -> ProcessPoolExecutor:
    """A pool of `workers` spawned processes: a fork after Polars started its threads can hang on a lock."""
    return ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"))


def _step(options: Options, step: str, part: tuple[int, int] = (0, 1)) -> None:  # pragma: no cover
    """Run one step with `options`, `part` for the thumbnails."""
    api, fs = hub.connect()
    STEPS[step](api, fs, options, part)


def run_all(
    options: Options,
    step: Callable[..., None] = _step,
    pool: Callable[[int], Executor] = process_pool,
) -> None:
    """Every step in one job: `FIRST`, then the thumbnail parts and the captions at once, then `LAST`."""
    for name in FIRST:
        step(options, name)
    with pool(options.parts + 1) as workers:
        jobs = [workers.submit(step, options, "thumbs", (i, options.parts)) for i in range(options.parts)]
        jobs.append(workers.submit(step, options, "captions"))
        for job in jobs:
            job.result()
    for name in LAST:
        step(options, name)


def main(*, step: str, options: Options) -> None:  # pragma: no cover
    """Run one step of the explorer build, or `all` of them."""
    if step == "all":
        run_all(options)
    else:
        _step(options, step, options.part)
