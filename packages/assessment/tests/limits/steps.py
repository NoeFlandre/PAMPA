"""The heavy steps of the Assessment on large made-up data, with the memory and the time that each may take.

``make limits`` runs them (``pampa_common.limits``), and so does the Limits workflow every week.
``tests/test_limits.py`` runs them on tiny data, so that a change of the code or of the tables shows at once.

The data have the columns, the types and the proportions of the Corpus and of the Photos. Their files stand
for the Hub, and one class stands for the land-cover maps: no step downloads anything.
"""

from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import polars as pl
from pampa_common.limits import Step
from pampa_common.made_up import N, numbered, rows_in, text, write, write_vectors
from pampa_common.watch import Limit

from pampa_assessment import settings
from pampa_assessment.cli import hub_io, neighbours, prepare
from pampa_assessment.prepare import photos, worldcover
from pampa_assessment.prepare.labelling import Label
from pampa_assessment.prepare.pool import add_cells
from pampa_assessment.publish.record import write_record

FILES = 32  # files of sentences, as many or more than the parts that a step reads
POLYGON_ROWS = 20  # sentences of a polygon
CROPLAND = 40  # the class of every place
DIMS = 1024


def _place(numbers: pl.Expr) -> list[pl.Expr]:
    return [
        (-55 + numbers.hash(seed=1) % 125_000 / 1000).alias("lat"),
        (-180 + numbers.hash(seed=2) % 359_000 / 1000).alias("lon"),
    ]


def _name(numbers: pl.Expr) -> pl.Expr:
    """32 characters for each number, in no order: an ``id``."""
    halves = [numbers.hash(seed=seed).cast(pl.String).str.zfill(20) for seed in (3, 4)]
    return pl.concat_str(halves).str.slice(4, 32)


def make_corpus(folder: Path, size: int) -> None:
    """``size`` sentences with their labels, and their polygons. Half are in English, a third are relevant."""
    english = N % 2 == 0
    for file, numbers in numbered(size, -(-size // FILES)):
        rows = numbers.select(
            *_place(N // POLYGON_ROWS),
            id=_name(N),
            text=text("sentence"),
            translation=pl.when(english).then(pl.lit("original")).otherwise(pl.lit("nllb")),
            polygon_ids=pl.concat_list(pl.format("way/{}", N // POLYGON_ROWS)),
            region=pl.lit("france"),
            text_en=text("english"),
            translation_language=pl.lit("fra_Latn"),
        )
        write(rows, folder / "data/website/eng_Latn" / f"train-{file:05d}.parquet")
    decision = pl.when(N % 3 == 0).then(pl.lit("yes")).otherwise(pl.lit("no"))
    rounds = settings.LABELLING_ROUNDS[settings.DEFAULT_ROUND]
    write(pl.DataFrame({"n": range(size)}).select(id=_name(N), decision=decision), folder / rounds)
    polygons = pl.DataFrame({"n": range(-(-size // POLYGON_ROWS))}).select(
        polygon_id=pl.format("way/{}", N),
        geometry=pl.lit(b"outline" * 100),
        eunis_code=pl.lit([1101, 9101]),
        eunis_shares=pl.lit([0.95, 0.05]),
    )
    write(polygons.drop("geometry"), folder / "polygons/eunis/train-00000.parquet")
    write(polygons.select("polygon_id", "geometry"), folder / "polygons/shapes/train-00000.parquet")


def _one_class(shapes: list[bytes], *_: object) -> list[Label]:
    return [Label((CROPLAND,), (1.0,), "polygon")] * len(shapes)


def _one_code(lons: list[float], *_: object) -> list[int]:
    return [CROPLAND] * len(lons)


def prepare_corpus(folder: Path) -> int:
    """``prepare --landuse no``, the larger pool, with the files of the Hub on the disk."""

    def files(prefix: str, _revision: str = "") -> list[str]:
        return [str(path.relative_to(folder)) for path in (folder / prefix).rglob("*.parquet")]

    def local(names: list[str], _revision: str) -> nullcontext[list[Path]]:
        return nullcontext([folder / name for name in names])

    with patch.multiple(hub_io, source_files=files, downloaded=local, eunis_legend=lambda _: _legend()):
        prepare._prepare(folder / "root", landuse="no")
    return rows_in(folder / "root" / "order.parquet")


def _legend() -> pl.DataFrame:
    return worldcover.legend_table()


def prepare_translated(folder: Path) -> int:
    """``prepare-translated --task worldcover``, on the local copy of the Corpus that it asks for."""
    translated, matched = folder / "translated", folder / "matched"
    with patch.multiple(worldcover, label_wkb=_one_class, tile_keys=list):
        prepare._prepare_translated(folder, settings.DEFAULT_ROUND, "worldcover", translated, matched)
    return min(rows_in(root / "order.parquet") for root in (translated, matched))


def make_photos(folder: Path, size: int) -> None:
    """The index of ``size`` photos and the captions of both models."""
    numbers = pl.DataFrame({"n": range(size)})
    names = [pl.lit("flickr").alias("platform"), pl.format("photo-{}", N).alias("photo_id")]
    write(numbers.select(*names, *_place(N // 40), status=pl.lit("ok")), folder / "index__0.parquet")
    for file, rows in numbered(size, 500_000):
        for captioner in photos.CAPTIONERS:
            caption = pl.concat_str([text(f"{captioner} {part}") for part in range(4)])
            captions = rows.select(*names, caption=caption, finish_reason=pl.lit("stop"))
            write(captions, folder / f"captions__{photos.caption_folder(captioner)}__{file}.parquet")


def prepare_photos(folder: Path) -> int:
    """``prepare-photos``."""
    with patch.object(photos, "point_codes", _one_code):
        prepare._prepare_photos(folder, folder, folder / "map", folder / "out")
    return rows_in(folder / "out" / "order.parquet")


def make_root(folder: Path, size: int) -> None:
    """A run's sample of ``size`` sentences with their classes and their vectors."""
    rows = pl.DataFrame({"n": range(size)}).select(
        *_place(N // POLYGON_ROWS),
        id=_name(N),
        text=text("sentence"),
        polygon_id=pl.format("way/{}", N // POLYGON_ROWS),
        gold_codes=pl.concat_list(pl.lit(10) + N % 4 * 10),
    )
    write(add_cells(rows), folder / "order.parquet")
    write_vectors(rows.select("id"), folder / "vectors.parquet", DIMS)
    write(_legend(), folder / "legend.parquet")
    write_record(folder, {"task": "worldcover", "folder": "worldcover/sentences/yes/lfm25"})


def nearest_neighbours(folder: Path) -> int:
    """``knn --device cpu``, then ``knn-places --device cpu``."""
    neighbours._knn(folder, "cpu")
    neighbours._knn_places(folder, "cpu")
    return rows_in(folder / neighbours.KNN_DIR / "predictions.parquet")


STEPS = {
    "prepare": Step(
        "The pool of the irrelevant sentences",
        make_corpus,
        prepare_corpus,
        50_000_000,
        Limit(6.5, 15),
    ),
    "prepare-translated": Step(
        "The translated pool and its English one", make_corpus, prepare_translated, 50_000_000, Limit(6, 10)
    ),
    "prepare-photos": Step("The pool of the photos", make_photos, prepare_photos, 9_000_000, Limit(5.5, 10)),
    "knn": Step(
        "The nearest neighbours on the processor", make_root, nearest_neighbours, 100_000, Limit(2.5, 10)
    ),
}
