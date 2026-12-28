from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import h3
import numpy as np
import polars as pl

from pampa_assessment import settings
from pampa_assessment.answer.pipeline import Generation, RunConfig, build_rows
from pampa_assessment.identifiers import Cell, Revision
from pampa_assessment.legend import Legend
from pampa_assessment.neighbours.knn import CARD_K
from pampa_assessment.publish.card import KnnResults
from pampa_assessment.publish.comparison import Variant
from pampa_assessment.score.metrics import F1Scores
from pampa_assessment.score.scoring import score_prefixes, summarize

CONFIG = RunConfig(
    model="model",
    model_revision=Revision("rev"),
    source_revision=Revision("data"),
    seed=1,
    engine="fake",
    gpu="A100",
)


def photo_order() -> pl.DataFrame:
    """A prepared photo order of one photo, with the text of both captioners."""
    return pl.DataFrame(
        {
            "id": ["flickr/1"],
            "gemma4": ["gemma words"],
            "lfm3_vl": ["lfm words"],
            "region": ["flickr"],
            "polygon_id": ["flickr/1"],
            "cell": ["8a"],
            "lat": [46.0],
            "lon": [7.0],
            "gold_codes": [[4001]],
            "round": [0],
            "position": [0],
        }
    )


class FakeEngine:
    """Answer every prompt with one fixed text and count the calls."""

    def __init__(self, text: str = "FINAL: MA211") -> None:
        self.text = text
        self.calls = 0

    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        self.calls += 1
        return [Generation(self.text, "stop") for _ in prompts]


def make_order(count: int) -> pl.DataFrame:
    """Return a small order table with the columns the pipeline expects."""
    return pl.DataFrame(
        {
            "id": [f"s{index}" for index in range(count)],
            "text": [f"sentence {index}" for index in range(count)],
            "region": ["r"] * count,
            "polygon_id": [f"way/{index}" for index in range(count)],
            "cell": ["851fb467fffffff"] * count,
            "lat": [45.0] * count,
            "lon": [5.0] * count,
            "gold_codes": [[1101]] * count,
            "round": list(range(count)),
            "position": list(range(count)),
        },
        schema_overrides={"gold_codes": pl.List(pl.Int64)},
    )


def make_results(legend: Legend) -> pl.DataFrame:
    """Return three scored sentences: a hit, a truncated answer and a miss."""
    answers = [
        Generation("FINAL: MA211", "stop"),
        Generation("x", "length"),
        Generation("nothing", "stop"),
    ]
    return build_rows(make_order(3), answers, legend, CONFIG, created_at="t")


def knn_results() -> KnnResults:
    """Neighbours at two k and three levels, each interval as narrow as its score."""
    rows = [
        {
            "k": k,
            "sentences": 2,
            "level": level,
            "micro_f1": 0.1 * level,
            "macro_f1": 0.01 * level,
            "baseline_micro_f1": 0.3,
            "baseline_macro_f1": 0.03,
            "baseline": "URBAN",
            "labels": 3,
        }
        for k in (CARD_K, 50)
        for level in (1, 2, 3)
    ]
    regions = pl.DataFrame({"parent": ["82194ffffffffff", "821e9ffffffffff"], "test": [True, False]})
    ends = [pl.col("^.*_f1$").name.suffix(end) for end in ("_low", "_high")]
    return KnnResults(pl.DataFrame(rows).with_columns(ends), regions)


PLACES = {"paris": (48.85, 2.35), "rome": (41.9, 12.5), "oslo": (59.9, 10.75)}


def cell(place: str) -> Cell:
    lat, lon = PLACES[place]
    return Cell(h3.latlng_to_cell(lat, lon, 5))


def nearest_by_dot(queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    scores = queries @ keys.T
    found = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    return found, np.take_along_axis(scores, found, axis=1)


RASTER_CRS = "EPSG:3035"  # the CRS of the EUNIS raster, which the fake rasters copy


def write_raster(path: Path, data: np.ndarray) -> Path:
    """Write a 10 by 10 EPSG:3035 raster, unit pixels, origin (0, 10), nodata 65535."""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    from pampa_assessment.prepare.labelling import NODATA

    with MemoryFile() as memory:
        with memory.open(
            driver="GTiff",
            height=10,
            width=10,
            count=1,
            dtype="uint16",
            crs=RASTER_CRS,
            transform=from_origin(0, 10, 1, 1),
            nodata=NODATA,
        ) as dst:
            dst.write(data, 1)
        path.write_bytes(memory.read())
    return path


def counted_scores(gold: Sequence[frozenset[str]], predicted: Sequence[frozenset[str]]) -> F1Scores:
    """Micro and macro F1 by their definition, one text at a time: the reference for ``metrics.score``."""
    right: Counter[str] = Counter()
    either: Counter[str] = Counter()
    for truth, guess in zip(gold, predicted, strict=True):
        right.update(truth & guess)
        either.update(truth)
        either.update(guess)
    each = [2 * right[label] / count for label, count in either.items()]
    return F1Scores(
        micro_f1=2 * right.total() / either.total() if either else 0.0,
        macro_f1=sum(each) / len(each) if each else 0.0,
        labels=len(each),
    )


def make_variant(
    legend: Legend,
    landuse: str,
    pool: int,
    labelling_round: str = settings.DEFAULT_ROUND,
) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse=landuse,
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=pool,
        knn=knn_results(),
        labelling_round=labelling_round,
    )


def score_frame(**changes: object) -> pl.DataFrame:
    """One row of scores at level 1, as the scoring code writes it, with ``changes``.

    A changed F1 gets an interval of 0.01 on each side.
    """
    row: dict[str, object] = {"sentences": 2, "level": 1, "baseline": "URBAN", "labels": 3}
    for name in ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1"):
        value = cast("float", changes.get(name, 0.5))
        row |= {name: value, f"{name}_low": value - 0.01, f"{name}_high": value + 0.01}
    return pl.DataFrame([row | changes])


def gap_table(micro: tuple[float, float], macro: tuple[float, float]) -> pl.DataFrame:
    """A per-text location gap table, as ``location/gap.parquet`` holds it, at level 1."""
    rows = []
    for metric, (text, location) in (("micro_f1", micro), ("macro_f1", macro)):
        gap = text - location
        rows.append(
            {
                "level": 1,
                "metric": metric,
                "text_k": 5,
                "location_k": 5,
                "texts": 2,
                "text": text,
                "location": location,
                "gap": gap,
                "gap_low": gap - 0.01,
                "gap_high": gap + 0.01,
            }
        )
    return pl.DataFrame(rows)
