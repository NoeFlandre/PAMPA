from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import h3
import numpy as np
import polars as pl

from pampa_assessment.card import KnnResults, PlaceResults, render
from pampa_assessment.identifiers import Cell, Revision
from pampa_assessment.knn import CARD_K
from pampa_assessment.legend import Legend
from pampa_assessment.metrics import F1Scores
from pampa_assessment.pipeline import Generation, RunConfig, build_rows
from pampa_assessment.scoring import score_prefixes, summarize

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


def full_card(legend: Legend) -> str:
    """Return the card rendered with all three experiments."""
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    return render(
        metrics,
        summarize(rows),
        legend,
        pool=10,
        knn=knn_results(),
        places=place_results(),
    )


def knn_results() -> KnnResults:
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
    summary = {
        "test_sentences": 2,
        "test_without_vector": 0,
        "train_sentences": 1500,
        "train_dropped_copies": 7,
        "train_without_vector": 3,
        "test_cells": 1,
        "train_cells": 4,
    }
    regions = pl.DataFrame({"parent": ["82194ffffffffff", "821e9ffffffffff"], "test": [True, False]})
    return KnnResults(pl.DataFrame(rows), summary, regions)


def place_results() -> PlaceResults:
    rows = [
        {
            "k": k,
            "bucket": name,
            "sentences": places,
            "level": level,
            "micro_f1": 0.1 * level + 0.01 * k,
            "macro_f1": 0.01 * level,
            "baseline_micro_f1": 0.3,
            "baseline_macro_f1": 0.03,
            "baseline": "URBAN",
            "labels": 3,
        }
        for k in (CARD_K, 50)
        for name, places in (("all", 30), ("1", 10), ("2-4", 20))
        for level in (1, 2, 3)
    ]
    return PlaceResults(pl.DataFrame(rows), {"test_places": 30, "train_places": 900})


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

    from pampa_assessment.labelling import NODATA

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


def configs_of(card: str) -> dict[str, list[str]]:
    """Return each dataset config of a card's front matter with its data files."""
    front = card.split("\n---\n", 1)[0]
    configs: dict[str, list[str]] = {}
    for block in front.split("- config_name: ")[1:]:
        name, *lines = block.splitlines()
        configs[name] = [line.removeprefix("  - ") for line in lines if line.startswith("  - ")]
    return configs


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
