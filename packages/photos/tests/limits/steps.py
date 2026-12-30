"""The heavy steps of PAMPA Photos on large made-up data, with the memory and the time that each may take.

``make limits`` runs them (``pampa_common.limits``), and so does the Limits workflow every week.
``tests/test_limits.py`` runs them on tiny data, so that a change of the code or of the tables shows at once.

The data have the columns, the types and the proportions of the dataset: photos per place, the part of them
that the explorer shows, the size of a thumbnail. The files stand for the Hub: no step downloads or sends
anything.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING
from unittest.mock import patch

import h3
import polars as pl
import pyarrow.parquet as pq
from pampa_common import countries
from pampa_common.limits import Step
from pampa_common.made_up import N, numbered, rows_in, text, world, write, write_vectors
from pampa_common.watch import Limit

from pampa_photos import hub
from pampa_photos.embed import landscape_embeddings
from pampa_photos.embed.images import DIM
from pampa_photos.fetch import index, links, source
from pampa_photos.hub import Hub, Revision
from pampa_photos.layout import LANDSCAPE
from pampa_photos.publish import explorer

if TYPE_CHECKING:
    from contextlib import AbstractContextManager
    from pathlib import Path

FILE_ROWS = 20_000  # rows of a file of vectors in the dataset
SOURCE_ROWS = 120_000  # and in the iNaturalist filtering dataset
PLATFORMS = pl.Series(["flickr", "mapillary", "wikimedia", LANDSCAPE])
CELL_PHOTOS = 40  # photos of one platform at one place, far from the next one
SAMPLED = 20  # the explorer shows one photo in this many
REVISION = Revision("0" * 40)


def _photo() -> list[pl.Expr]:
    return [
        pl.lit(PLATFORMS).gather(N % len(PLATFORMS)).alias("platform"),
        pl.format("photo-{}", N).alias("photo_id"),
    ]


def _photos(numbers: pl.DataFrame, size: int) -> pl.DataFrame:
    """Rows of ``index/`` before their country."""
    place = N.hash(seed=1) % (size // CELL_PHOTOS)
    return numbers.select(
        *_photo(),
        lat=-55 + place.hash(seed=2) % 125_000 / 1000,
        lon=-180 + place.hash(seed=3) % 359_000 / 1000,
        license=pl.lit("CC BY 4.0"),
        status=pl.lit("ok"),
        shard=pl.format("flickr/shard-{}.parquet", N // 500),
        captured_at=pl.lit("2012-03-04"),
        url=pl.format("https://live.example.org/65535/{}_large.jpg", N),
    )


def _local(folder: Path) -> AbstractContextManager[object]:
    """The files of ``folder`` in the place of those of the dataset on the Hub."""
    return patch.multiple(
        hub,
        fetch_bytes=lambda path, revision: (folder / path).read_bytes(),
        read_columns=lambda _fs, path, columns, _revision=None: pq.read_table(folder / path, columns=columns),
        list_files=lambda _api, prefix: _paths(folder, prefix),
        commit=lambda *_: None,
    )


def _paths(folder: Path, prefix: str) -> list[str]:
    paths = sorted(str(path.relative_to(folder)) for path in folder.rglob("*.parquet"))
    return [path for path in paths if path.startswith(prefix)]


# --- The explorer -------------------------------------------------------------------------------------------


def _captions(numbers: pl.DataFrame, model: str) -> pl.DataFrame:
    """The captions of a model: about 680 characters each."""
    return numbers.select(*_photo(), caption=pl.concat_str([text(f"{model} {part}") for part in range(4)]))


def make_captioned(folder: Path, size: int) -> None:
    """The index of ``size`` photos, and the caption vectors of both models."""
    for file, numbers in numbered(size, FILE_ROWS):
        write(_photos(numbers, size), folder / "index" / f"part-{file:05d}.parquet")
        for model in explorer.MODELS:
            path = folder / "caption_embeddings" / model / "flickr" / f"part-{file:05d}.parquet"
            write_vectors(numbers.select(_photo()), path, explorer.CAPTION_DIMS)


def explorer_means(folder: Path) -> int:
    """``explorer means`` after its download."""
    path = explorer._write_pieces(explorer.local_means(folder), folder / "means.parquet")
    return rows_in(path)


def make_captions(folder: Path, size: int) -> None:
    """The captions of ``size`` photos with their vectors, and the photos that the explorer shows."""
    for file, numbers in numbered(size, FILE_ROWS):
        name = f"flickr/part-{file:05d}.parquet"
        for model in explorer.MODELS:
            write(_captions(numbers, model), folder / "captions" / model / name)
            vectors = folder / "caption_embeddings" / model / name
            write_vectors(numbers.select(_photo()), vectors, explorer.CAPTION_DIMS)
    write(pl.DataFrame({"n": range(0, size, SAMPLED)}).select(_photo()), folder / "plan.parquet")


def explorer_captions(folder: Path) -> int:
    """``explorer captions``, with the files of the Hub on the disk."""
    options = explorer.Options(REVISION, folder / "out")
    keys = pl.read_parquet(folder / "plan.parquet")
    with _local(folder), patch.object(explorer, "_PACER"):
        explorer.run_captions(_paths(folder, "caption"), keys, (0, 1), options)
    written = [folder / "out" / name / "part-00000.parquet" for name, _ in explorer.caption_folders()]
    return sum(map(rows_in, written))


THUMB_BYTES = 15_000


def make_sample(folder: Path, size: int) -> None:
    """What the steps before ``assemble`` leave, for ``size`` photos."""
    numbers = pl.DataFrame({"n": range(size)})
    photos = _photos(numbers, max(size, CELL_PHOTOS)).with_columns(
        **{explorer.cell_column(r): pl.lit(h3.latlng_to_cell(45, 5, r)) for r in explorer.CELL_RESOLUTIONS},
        page=pl.lit("https://live.example.org/photo"),
        credit=pl.lit("A photographer, CC BY 4.0"),
    )
    write(photos.drop("status", "license", "captured_at"), folder / "plan.parquet")
    counts = {"resolution": [explorer.RESOLUTION], "cell": ["84"], "platform": ["flickr"], "photos": [1]}
    write(pl.DataFrame(counts), folder / "counts.parquet")
    write(pl.DataFrame(counts), folder / "means.parquet")
    thumbs = pl.Series([bytes([shade]) * THUMB_BYTES for shade in range(256)])
    for part, rows in numbered(size, size // 8 + 1):
        thumbed = rows.select(*_photo(), thumb=pl.lit(thumbs).gather(N % 256))
        write(thumbed, folder / "thumbs" / f"part-{part:05d}.parquet")
    for model in explorer.MODELS:
        write(_captions(numbers, model), folder / "captions" / model / "part-00000.parquet")
        vectors = folder / "caption_embeddings" / model / "part-00000.parquet"
        write_vectors(numbers.select(_photo()), vectors, explorer.CAPTION_DIMS)


def explorer_assemble(folder: Path) -> int:
    """``explorer assemble``."""
    return explorer.assemble(folder, REVISION)["photos"]


# --- The tables of all the photos ---------------------------------------------------------------------------


def make_index(folder: Path, size: int) -> None:
    """The source table of ``size`` photos, what ``fetch`` left of them, and their vectors' keys."""
    numbers = pl.DataFrame({"n": range(size)})
    photos = _photos(numbers, size)
    names = {name: raw for raw, name in source.RAW_RENAME.items()}
    write(photos.select(list(names)).rename(names), folder / "raw/geo_space_cleaned.parquet")
    write(countries.place(photos.head(size // 2), world()), folder / "work/manifest.parquet")
    for file, rows in numbered(size, 5000):
        attempts = _photos(rows, size).select("platform", "photo_id", "status", bytes=pl.lit(200_000))
        write(attempts, folder / "hub/data/flickr" / f"shard-{file:05d}.parquet")
    for file, rows in numbered(size, FILE_ROWS):
        write(rows.select(_photo()), folder / "hub/embeddings/flickr" / f"part-{file:05d}.parquet")


def build_index(folder: Path) -> int:
    """``index``, with the files of the Hub on the disk and no link to download."""
    no_link = pl.DataFrame(schema={"photo_id": pl.String, "url": pl.String})
    with (
        _local(folder / "hub"),
        patch.object(links, "wikimedia_links", lambda: no_link),
        patch.object(countries, "natural_earth", world),
        patch.dict(os.environ, PHOTOS_INPUTS=str(folder)),
    ):
        return index.run(Hub(), Hub(), folder / "work").height


def make_vectors(folder: Path, size: int) -> None:
    """The photo vectors of ``size`` iNaturalist photos, as the filtering dataset has them."""
    for file, numbers in numbered(size, SOURCE_ROWS):
        write_vectors(numbers.select(photo_id=N), folder / "source" / f"part-{file:05d}.parquet", DIM)


def copy_vectors(folder: Path) -> int:
    """``landscape-embeddings``, with the files of the Hub on the disk, for every photo."""
    paths = _paths(folder, "source/")
    photos = sum(rows_in(folder / path) for path in paths)
    shard_of = {photo: f"{LANDSCAPE}/shard-{photo // 500:05d}.parquet" for photo in range(photos)}
    with _local(folder / "hub"):
        return landscape_embeddings.run(
            Hub(), shard_of, paths, open_file=lambda path: (folder / path).open("rb"), work=folder / "work"
        )


STEPS = {
    "explorer-means": Step(
        "The mean caption vector of each place", make_captioned, explorer_means, 5_000_000, Limit(8.5, 40)
    ),
    "explorer-captions": Step(
        "The captions and vectors of the sample", make_captions, explorer_captions, 5_000_000, Limit(4, 10)
    ),
    "explorer-assemble": Step(
        "The files of the Photos Explorer", make_sample, explorer_assemble, 460_000, Limit(7.5, 10)
    ),
    "index": Step("The table of all the photos", make_index, build_index, 9_000_000, Limit(12, 10)),
    "landscape-embeddings": Step(
        "The vectors of the iNaturalist photos", make_vectors, copy_vectors, 2_500_000, Limit(12, 15)
    ),
}
