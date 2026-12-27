"""Check that the tables of the dataset agree with each other, with the borders and with the card.

``CHECKS`` is what ``pampa-photos crosscheck`` runs on a local copy of the dataset without its images (see
``pampa_common.crosscheck``). ``verify`` reads the image shards on the Hub, and the data contracts look at one
file at a time. These look across the tables: does every photo have its flags, its score and its captions, is
it in the country it claims, does the card give the numbers of the data.
"""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import polars as pl
from pampa_common import clock, countries
from pampa_common.crosscheck import Check, crosscheck, differences, unsaid

from pampa_photos import contracts, hub, layout, packs
from pampa_photos.config import work_root
from pampa_photos.curate import location, shape
from pampa_photos.curate.polygons import POLYGONS_DIR
from pampa_photos.publish import card, explorer, maps, stac
from pampa_photos.schema import FLAGS_DIR

if TYPE_CHECKING:
    from collections.abc import Callable

KEYS = location.KEYS
INDEX = "index/*.parquet"
FLAGS = f"{FLAGS_DIR}/*/*.parquet"
SCORES = "scores/*/*.parquet"
CAPTIONS = tuple(f"captions/{model}/*/*.parquet" for model in layout.CAPTION_MODELS)
POLYGONS = f"{POLYGONS_DIR}/*/*.parquet"
COUNTS = "explorer/counts.parquet"
# One row per stored photo in each. The embeddings are large: a copy without them skips their checks.
PER_PHOTO = {
    "its flags": FLAGS,
    "its landscape score": SCORES,
    **{f"its caption by {model}": f"captions/{model}/*/*.parquet" for model in layout.CAPTION_MODELS},
    "its image embedding": "embeddings/*/*.parquet",
    **{
        f"the embedding of its caption by {model}": f"caption_embeddings/{model}/*/*.parquet"
        for model in layout.CAPTION_MODELS
    },
}


def _stored(root: Path) -> pl.LazyFrame:
    return pl.scan_parquet(root / INDEX).filter(pl.col("status") == "ok")


def contracts_broken(root: Path) -> pl.DataFrame:
    """Each problem the data contracts find in a table."""
    found = [
        (str(file.relative_to(root)), problem)
        for file in sorted(root.rglob("*.parquet"))
        for problem in contracts.problems(file)
    ]
    return pl.DataFrame(found, schema={"file": pl.String, "problem": pl.String}, orient="row")


def _missing_from(pattern: str) -> Callable[[Path], pl.DataFrame]:
    """The check that a table has exactly one row per stored photo, with the shard the index gives."""

    def broken(root: Path) -> pl.DataFrame:
        table = pl.scan_parquet(root / pattern).select(*KEYS, "shard")
        return differences(_stored(root).select(*KEYS, "shard"), table, on=KEYS)

    return broken


def polygons_broken(root: Path) -> pl.DataFrame:
    """The photos of the polygons table that are not stored, or not in the shard the index gives."""
    linked = pl.scan_parquet(root / POLYGONS).select(*KEYS, "shard").unique()
    return differences(linked, _stored(root).select(*KEYS, "shard"), on=KEYS, subset=True)


def names_broken(root: Path) -> pl.DataFrame:
    """The rows of a pack that are not of its folder's platform, or not of a shard its name covers."""
    wrong = []
    for file in (path for pattern in (FLAGS, *CAPTIONS) for path in sorted(root.glob(pattern))):
        named = sorted(packs.expand([f"{file.parent.name}/{file.name}"]))
        strays = (pl.col("platform") != file.parent.name) | ~pl.col("shard").is_in(named)
        rows = pl.scan_parquet(file).filter(strays).select(*KEYS, "shard").collect()
        wrong.append(rows.with_columns(file=pl.lit(str(file.relative_to(root)))))
    return pl.concat(wrong)


def borders_broken(root: Path) -> pl.DataFrame:
    """The photos whose country or continent is not the one the borders give at their coordinates."""
    places = _stored(root).select("lat", "lon", "country", "continent").unique().collect()
    return differences(places.lazy(), countries.place(places).lazy(), on=["lat", "lon"])


def captions_broken(root: Path) -> pl.DataFrame:
    """The captions that are empty, or whose end does not go with the tokens they took."""
    tokens, budget = pl.col("n_new_tokens"), pl.col("max_new_tokens")
    right = (
        (pl.col("caption").str.strip_chars() != "")
        & (tokens > 0)
        & pl.when(pl.col("finish_reason") == "length").then(tokens == budget).otherwise(tokens <= budget)
        & pl.col("finish_reason").is_in(["stop", "length"])
    ).fill_null(value=False)
    columns = [*KEYS, "caption", "finish_reason", "n_new_tokens", "max_new_tokens", "model"]
    return pl.concat(
        pl.scan_parquet(root / pattern).select(columns).filter(~right).collect(engine="streaming")
        for pattern in CAPTIONS
    )


def flags_broken(root: Path) -> pl.DataFrame:
    """The photos whose flags are not those of their size, edge score, place, date and Gemma caption."""
    flags = pl.scan_parquet(root / FLAGS).drop("shard", "caption_similarity").collect()
    land = location.load_land(location.download_land(work_root() / "land"))
    captioned = location.read_caption_flags(root / "captions" / location.CAPTIONER)
    placed = location.location_flags(location.stored_photos(root / "index"), captioned, land, clock.now())
    again = shape.decide(flags.select(*KEYS, "edge_score")).select(*KEYS, "is_360").join(placed, on=KEYS)
    metres = pl.col("sea_km").round(3)  # the same distance, whatever the version of the geometry library
    return differences(flags.lazy().with_columns(metres), again.lazy().with_columns(metres), on=KEYS)


def explorer_broken(root: Path) -> pl.DataFrame:
    """The Explorer's photos per cell and platform that the index does not give."""
    index = pl.scan_parquet(root / INDEX).select(*KEYS, "status", "license", "lat", "lon").collect()
    keys = ["resolution", "cell", "platform"]
    return differences(pl.scan_parquet(root / COUNTS), explorer.cell_counts(index).lazy(), on=keys)


def stac_broken(root: Path) -> pl.DataFrame:
    """The edges and dates of the STAC Collection that the index does not give."""
    said = json.loads((root / stac.PATH).read_text(encoding="utf-8"))["extent"]
    box, dates = stac.extent(pl.scan_parquet(root / INDEX), clock.now())
    given = "\n".join([*(json.dumps(edge) for edge in box), *(f"{day:%Y-%m-%dT%H:%M:%SZ}" for day in dates)])
    return unsaid(json.dumps(said), given)


def card_broken(root: Path) -> pl.DataFrame:
    """The lines of the card, written again from the data, that the published card does not hold."""
    cells = maps.with_h3_cells(_stored(root).select("lat", "lon").collect())["h3_cell"].n_unique()
    with tempfile.TemporaryDirectory() as folder:
        work = Path(folder) / "dataset"
        shutil.copytree(card.CARD_DIR, work, ignore=shutil.ignore_patterns("assets"))
        again = card.write_card(root, work).read_text(encoding="utf-8")
    lines = [line for line in again.splitlines() if "Statistics updated" not in line]
    return unsaid(
        (root / "README.md").read_text(encoding="utf-8"),
        "\n".join([*lines, f"The captioned photos are in {cells:,} of these cells."]),
    )


CHECKS = (
    Check("every table keeps its data contract", (), contracts_broken),
    *(
        Check(
            f"every stored photo has {what}, and nothing else has", (INDEX, pattern), _missing_from(pattern)
        )
        for what, pattern in PER_PHOTO.items()
    ),
    Check("every photo in a Corpus polygon is stored", (INDEX, POLYGONS), polygons_broken),
    Check("every pack holds the shards its name says", (FLAGS, *CAPTIONS), names_broken),
    Check("every photo is in the country and continent it claims", (INDEX,), borders_broken),
    Check("every caption has its text and its tokens", CAPTIONS, captions_broken),
    Check("every flag is the one its photo gives", (INDEX, FLAGS, *CAPTIONS), flags_broken),
    Check("the Explorer's counts are those of the index", (INDEX, COUNTS), explorer_broken),
    Check("the STAC Collection gives the area and dates of the photos", (INDEX, stac.PATH), stac_broken),
    Check(
        "the card's numbers are those of the data",
        (INDEX, FLAGS, SCORES, POLYGONS, *CAPTIONS, "README.md"),
        card_broken,
    ),
)


def main(folder: Path, revision: str, *, embeddings: bool) -> None:
    """Download ``revision`` into ``folder`` and check it, its vectors only with ``embeddings``."""
    crosscheck(
        folder,
        CHECKS,
        lambda patterns: hub.download_files(patterns, folder, hub.Revision(revision)),
        embeddings=embeddings,
    )
