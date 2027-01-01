"""Make published results again from what they were made from, and compare them with a release.

``check`` takes a few pools. It runs on their texts the code that made the release, every step that needs no
GPU, and uploads nothing:

- the true classes, from the map itself: those of the texts of one region, whose polygon is found in the
  Corpus by its place, or those of the first photos of a pool of photos
- the order in which the sample was drawn, and its test regions
- the nearest neighbours by location, and their answers
- the answers that the published neighbours by text vote for
- the classes read from the language model's raw answers, and every score, by the checks of ``crosscheck``

What is not made again: the language model's answers and the neighbours by text need a GPU. The tests per
place are left out because their neighbours depend on the ids of the polygons, which were corrected after the
run.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

import numpy as np
import polars as pl
from pampa_common import parquet
from pampa_common.crosscheck import Check, differences, run
from pampa_common.hub import Hub, Revision

from pampa_assessment import settings
from pampa_assessment.layout import GEO_DIR, KNN_DIR, LLM_PREDICTIONS, METRICS, PREDICTIONS
from pampa_assessment.neighbours.knn import KS, VOTE_SHARE, build_sets, evaluate, predict, sample_area
from pampa_assessment.neighbours.location import SphereNearest, sphere_vectors
from pampa_assessment.prepare import eunis, worldcover
from pampa_assessment.prepare.labelling import point_codes
from pampa_assessment.prepare.sampling import round_robin
from pampa_assessment.publish.crosscheck import NEIGHBOURS, answers_broken, each_pool, scores_broken
from pampa_assessment.publish.root_card import REGIONS

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from pampa_assessment.legend import Legend
    from pampa_assessment.neighbours.knn import Sets
    from pampa_assessment.prepare.labelling import Label

WORKERS = 8  # map tiles and files read at once
PHOTOS = 200  # photos of a pool looked up on the map


@dataclass(frozen=True)
class GroundTruth:
    """A map: how to get it in a folder, the classes of polygons, and the class under each point."""

    get: Callable[[Path], Path]
    polygons: Callable[[list[bytes], Path], list[Label]]
    points: Callable[[list[float], list[float], Path], list[int | None]]


MAPS = {
    "eunis": GroundTruth(eunis.fetch_map, eunis.label_polygons, point_codes),
    "worldcover": GroundTruth(
        worldcover.write_map,
        partial(worldcover.label_wkb, workers=WORKERS),
        partial(worldcover.label_points, workers=WORKERS),
    ),
}


def fetch_shapes(region: str) -> pl.DataFrame:
    """The place and outline of each polygon of ``region``, in the Corpus the pools were drawn from."""
    import pyarrow.dataset as ds  # the rebuild extra, which the job image does not hold
    from pampa_common import remote

    return remote.read_folder(
        settings.SOURCE_DATASET,
        Revision(settings.SOURCE_DATASET_REVISION),
        "polygons/shapes",
        columns=["lat", "lon", "geometry"],
        where=ds.field("region") == region,
    )


def truth_broken(folder: Path, _legend: Legend, *, work: Path, region: str) -> pl.DataFrame:
    """The texts of ``region``, or the first photos, whose true classes the map does not give.

    Two polygons can have the same place: a text has the classes of one of them.
    """
    task = MAPS[folder.relative_to(work / "release").parts[0]]
    rows = pl.read_parquet(folder / LLM_PREDICTIONS)
    raster = task.get(work / "maps")
    gold = pl.col("gold_codes").list.sort()
    if "photos" in folder.parts:
        rows = rows.head(PHOTOS)
        codes = task.points(rows["lon"].to_list(), rows["lat"].to_list(), raster)
        found = rows.select("id", again=pl.Series([[[code]] for code in codes]))
    else:
        rows = rows.filter(pl.col("region") == region)
        shapes = pl.read_parquet(work / "shapes.parquet").join(rows, on=["lat", "lon"], how="semi")
        labels = task.polygons(shapes["geometry"].to_list(), raster)
        classes = pl.Series(
            [sorted(worldcover.gold_codes(label)) for label in labels], dtype=pl.List(pl.Int64)
        )
        places = shapes.select("lat", "lon", again=classes).group_by("lat", "lon").agg("again")
        found = rows.join(places, on=["lat", "lon"], how="left").select("id", "again")
    if rows.is_empty():
        return pl.DataFrame({"id": [None], "published": f"no text in {region}", "again": None})
    compared = rows.select("id", published=gold.cast(pl.List(pl.Int64))).join(found, on="id")
    return compared.filter(~pl.col("again").list.contains(pl.col("published")).fill_null(value=False))


def order_broken(folder: Path, _legend: Legend) -> pl.DataFrame:
    """The texts that the draw does not put where they are in the sample."""
    sample = pl.read_parquet(folder / LLM_PREDICTIONS, columns=["id", "cell", "position"])
    again = round_robin(sample.drop("position"), settings.SEED)
    place = pl.col("position").cast(pl.Int64)
    return differences(again.lazy().select("id", place), sample.lazy().select("id", place), on="id")


def _sets(folder: Path, legend: Legend) -> Sets:
    """The sample, split by region, each text with its place for a vector."""
    sample = pl.read_parquet(folder / LLM_PREDICTIONS)
    area = sample_area(sample)
    return build_sets(sample, sphere_vectors(sample), legend=legend, area=area, by_text=False)


def regions_broken(folder: Path, legend: Legend) -> pl.DataFrame:
    """The regions that the draw does not put on the same side of the split."""
    published = pl.scan_parquet(folder / KNN_DIR / REGIONS).select("parent", "test")
    return differences(_sets(folder, legend).regions.lazy(), published, on="parent")


def _unlike(again: pl.DataFrame, published: Path) -> pl.DataFrame:
    """The texts and k whose true classes or answer are not the published ones."""
    classes = pl.col("gold_identifiers", "predicted").list.sort().list.join(", ")
    here, there = (
        table.select("id", pl.col("k").cast(pl.Int64), classes)
        for table in (again.lazy(), pl.scan_parquet(published))
    )
    return differences(here, there, on=["id", "k"])


def location_broken(folder: Path, legend: Legend) -> pl.DataFrame:
    """The answers of the nearest neighbours by location that are not the published ones."""
    sets = _sets(folder, legend)
    again, _ = evaluate(sets.train, sets.test, nearest=SphereNearest())
    return _unlike(again, folder / GEO_DIR / PREDICTIONS)


def votes_broken(folder: Path, legend: Legend) -> pl.DataFrame:
    """The answers of the nearest neighbours by text that are not what the published neighbours vote for."""
    sets = _sets(folder, legend)
    published = pl.read_parquet(folder / NEIGHBOURS, columns=["id", "neighbours"])
    row = dict(zip(sets.train["id"], range(sets.train.height), strict=True))
    found = np.array([[row[name] for name in names] for names in published["neighbours"].to_list()])
    test = published.select("id").join(sets.test, on="id", how="left", maintain_order="left")
    return _unlike(predict(test, sets.train, found, KS, VOTE_SHARE), folder / KNN_DIR / PREDICTIONS)


def checks(legends: Mapping[str, Legend], work: Path, pools: Sequence[str], region: str) -> tuple[Check, ...]:
    """What must hold in ``work / "release"``, a copy of ``pools``."""
    each = partial(each_pool, legends, pools=pools)
    llm, knn = f"**/{LLM_PREDICTIONS}", f"**/{KNN_DIR}"
    truth = partial(truth_broken, work=work, region=region)
    return (
        Check("the maps give the true classes", (llm,), each(truth)),
        Check("the sample is drawn in the published order", (llm,), each(order_broken)),
        Check("the test regions are drawn as published", (llm, f"{knn}/{REGIONS}"), each(regions_broken)),
        Check(
            "the nearest neighbours by location answer as published",
            (llm, f"**/{GEO_DIR}/{PREDICTIONS}"),
            each(location_broken),
        ),
        Check(
            "the published neighbours by text vote for the published answers",
            (llm, f"**/{NEIGHBOURS}", f"{knn}/{PREDICTIONS}"),
            each(votes_broken),
        ),
        Check("the raw answers of the model give the published classes", (llm,), each(answers_broken)),
        Check("the answers give the published scores", (llm, f"**/{METRICS}"), each(scores_broken)),
    )


def check(
    revision: str, work: Path, legends: Mapping[str, Legend], *, pools: Sequence[str], region: str
) -> int:
    """Make ``pools`` of ``revision`` again in ``work`` and compare them: how many checks failed.

    A map already in ``work`` is not downloaded again.
    """
    release = work / "release"
    shutil.rmtree(release, ignore_errors=True)  # another release may have left its files there
    hub = Hub()
    commit = hub.revision(settings.RESULTS_DATASET, revision)
    hub.snapshot(settings.RESULTS_DATASET, [f"{pool}/*" for pool in pools], revision=commit, dest=release)
    parquet.save(work / "shapes.parquet", fetch_shapes(region))
    return run(release, checks(legends, work, pools, region))
