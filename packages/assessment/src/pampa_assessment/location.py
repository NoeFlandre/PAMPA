"""The location-only baseline: nearest neighbours by place, the text never read.

The nearest-neighbour test (``knn``) gives each test text the classes of its most
similar training texts. Similar texts often come from nearby places, which share
their land cover, so part of that score may be geography. This baseline runs the
same split, pool, vote and scores with one change: a text's vector is its point on
the unit sphere, so its nearest neighbours are the training texts closest on the
map, by great-circle distance. The held-out regions keep them outside the test
text's own region, as for the text. The gap between the two methods, paired on the
same test texts, is what the words add to the place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import h3
import numpy as np
import polars as pl
from scipy.spatial import KDTree

from pampa_assessment.card import exhibit, markdown_table
from pampa_assessment.knn import CARD_K, KS, run_knn
from pampa_assessment.layout import (
    GEO_DIR,
    GEO_PLACES_DIR,
    KNN_DIR,
    PLACES_DIR,
    PREDICTIONS,
    SUMMARY,
)
from pampa_assessment.layout import (
    METRICS as METRICS_FILE,
)
from pampa_assessment.metrics import (
    BATCH_CELLS,
    CONFIDENCE,
    RESAMPLES,
    SEED,
    label_counts_by_level,
    resample_weights,
    weighted_f1,
)
from pampa_assessment.places import run_places
from pampa_assessment.scoring import label_sets

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence
    from pathlib import Path

    from pampa_assessment.knn import Sets
    from pampa_assessment.legend import Legend

# Mean Earth radius (IUGG), in km.
EARTH_RADIUS_KM = 6371.0088
# Each pool folder holds the baseline beside the text's knn/ and knn_places/.
GAP = "gap.parquet"
# The files of each test folder that the comparison reads.
TEST_FILES = (PREDICTIONS, METRICS_FILE, SUMMARY)
TASKS = ("eunis", "worldcover")
METRICS = ("micro_f1", "macro_f1")
_INTRO = (
    "When the nearest neighbours guess a text's land right, is it thanks to what the text says, or "
    "because similar texts come from nearby places, which share their land? This baseline runs the same "
    "test with the text never read: each test text takes the classes of the k training texts **closest "
    "on the map** (great-circle distance between the centres of their H3 cells, about 9 km across), "
    "whatever they say. Everything else is the text test's: the "
    "same test texts, the same training pool, the same held-out regions (so the closest neighbours also "
    "lie outside the test text's region), the same vote, k values and scores. A place's point is the "
    "mean of its texts' points."
)
_READING = (
    f"Level-1 F1, both methods at k = {CARD_K}. *Words add*: nearest neighbours by text minus by location, "
    "with its 95% paired bootstrap interval (1,000 resamples of the same test texts). A gap near zero means "
    "the text test mostly reads geography. *Nearest*: the median distance from a test text to its closest "
    "training text."
)
_FILES = (
    f"Every level, metric and k is in each pool folder's `{GEO_DIR}/` (per text) and `{GEO_PLACES_DIR}/` "
    f"(per place, sentence pools): `predictions.parquet`, `metrics.parquet`, `summary.json` and `{GAP}`."
)


@dataclass(frozen=True)
class Located:
    """One pool's gap tables, per text and per place (sentence pools only), and its median distance."""

    texts: pl.DataFrame
    places: pl.DataFrame | None
    nearest_km: float

    def tables(self) -> list[tuple[str, pl.DataFrame]]:
        """Return each gap table with the folder it belongs in."""
        pairs = ((GEO_DIR, self.texts), (GEO_PLACES_DIR, self.places))
        return [(folder, table) for folder, table in pairs if table is not None]


def sphere_vectors(frame: pl.DataFrame) -> pl.DataFrame:
    """Return ``id`` and ``vector``: the centre of each row's H3 ``cell`` as a point on the unit sphere.

    The dot product of two such points is the cosine of the angle between them, so the most
    similar vectors are the closest places. Every pool keeps each text's resolution-5 cell
    (about 9 km across), not always its coordinates, so the cell's centre is the text's place.
    """
    cells = frame["cell"].unique().to_list()
    lat, lon = np.radians(np.array([h3.cell_to_latlng(cell) for cell in cells]).reshape(-1, 2)).T
    points = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=1)
    centres = pl.DataFrame(
        {"cell": cells, "vector": pl.Series(points.astype(np.float32), dtype=pl.Array(pl.Float32, 3))}
    )
    return frame.select("id", "cell").join(centres, on="cell", how="left", maintain_order="left").drop("cell")


class SphereNearest:
    """Exact top-k search over points on the unit sphere, on the CPU (a k-d tree)."""

    def __call__(self, queries: np.ndarray, keys: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the indices and cosines of each query's k nearest keys, nearest first."""
        chords, found = KDTree(keys).query(queries, k=k, workers=-1)
        chords, found = np.reshape(chords, (len(queries), k)), np.reshape(found, (len(queries), k))
        # Two unit vectors a chord c apart have the cosine 1 - c²/2.
        return found, 1 - chords**2 / 2


def kilometres(cosines: np.ndarray) -> np.ndarray:
    """Return the great-circle distances, in km, of points whose angles have these cosines."""
    return EARTH_RADIUS_KM * np.arccos(np.clip(cosines, -1.0, 1.0))


def nearest_km(neighbours: pl.DataFrame) -> float:
    """Return the median distance, in km, from a test text to its closest training text."""
    closest = neighbours["similarities"].list.first().to_numpy()
    return float(np.median(kilometres(closest)))


def read_located(folder: Path, legend: Legend) -> Located | None:
    """Return a downloaded pool folder's gap tables, or None while it has no baseline."""
    if not (folder / GEO_DIR / PREDICTIONS).exists():
        return None
    summary = json.loads((folder / GEO_DIR / SUMMARY).read_text(encoding="utf-8"))
    places = None
    if (folder / GEO_PLACES_DIR / PREDICTIONS).exists():
        places = gap(_answers(folder / PLACES_DIR), _answers(folder / GEO_PLACES_DIR), legend)
    return Located(
        gap(_answers(folder / KNN_DIR), _answers(folder / GEO_DIR), legend), places, summary["nearest_km"]
    )


def _answers(folder: Path) -> pl.DataFrame:
    return pl.read_parquet(folder / PREDICTIONS)


def gap(text: pl.DataFrame, location: pl.DataFrame, legend: Legend) -> pl.DataFrame:
    """Return, per level and metric, text minus location F1 with its paired bootstrap interval.

    Both methods answer at ``CARD_K``; both must answer the same texts.
    """
    text_k = location_k = CARD_K
    ours = text.filter(pl.col("k") == text_k).sort("id")
    theirs = location.filter(pl.col("k") == location_k).sort("id")
    if ours["id"].to_list() != theirs["id"].to_list():
        msg = "the text and location answers are not on the same texts"
        raise ValueError(msg)
    gold = label_sets(ours["gold_identifiers"])
    ours_counts = label_counts_by_level(gold, label_sets(ours["predicted"]), legend)
    theirs_counts = label_counts_by_level(gold, label_sets(theirs["predicted"]), legend)
    rows = []
    for level in legend.levels:
        point, low, high = paired_bootstrap(ours_counts[level], theirs_counts[level])
        for column, metric in enumerate(METRICS):
            rows.append(
                {
                    "level": level,
                    "metric": metric,
                    "text_k": text_k,
                    "location_k": location_k,
                    "texts": ours.height,
                    "text": float(point[0, column]),
                    "location": float(point[1, column]),
                    "gap": float(point[0, column] - point[1, column]),
                    "gap_low": float(low[column]),
                    "gap_high": float(high[column]),
                }
            )
    return pl.DataFrame(rows)


def paired_bootstrap(ours: np.ndarray, theirs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return both scores (2, metrics) and the interval of their difference, each resample shared."""
    texts = ours.shape[0]
    whole = np.ones((1, texts), dtype=np.float32)
    point = np.concatenate([weighted_f1(ours, whole), weighted_f1(theirs, whole)])
    rng = np.random.default_rng(SEED)
    batch = max(1, BATCH_CELLS // texts)
    differences = []
    for start in range(0, RESAMPLES, batch):
        weights = resample_weights(rng, min(batch, RESAMPLES - start), texts)
        differences.append(weighted_f1(ours, weights) - weighted_f1(theirs, weights))
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(np.concatenate(differences), [tail, 1 - tail], axis=0)
    return point, low, high


def location_section(pools: Mapping[str, Located]) -> str:
    """Return the card section of the baseline: per text for every pool, then per place."""
    texts = markdown_table(
        [
            "Pool",
            "By text, micro F1",
            "By location, micro F1",
            "Words add, micro F1",
            "Words add, macro F1",
            "Nearest",
        ],
        [[*_cells(name, pool.texts), f"{pool.nearest_km:,.0f} km"] for name, pool in pools.items()],
    )
    places = markdown_table(
        ["Pool", "By text, micro F1", "By location, micro F1", "Words add, micro F1", "Words add, macro F1"],
        [_cells(name, pool.places) for name, pool in pools.items() if pool.places is not None],
    )
    parts = [
        "## Location only",
        _INTRO,
        _READING,
        "### Per text",
        exhibit(
            "Each pool's test texts, by what they say and by where they are:",
            texts,
            "one row per pool; F1 at level 1 (0 to 1); the gap with its 95% paired bootstrap interval in "
            "brackets; the median distance to the closest training text, in km.",
        ),
        "### Per place",
        exhibit(
            "The same test on places, each place's point the mean of its texts' points "
            "(sentence pools only):",
            places,
            "one row per sentence pool; F1 at level 1 (0 to 1); the gap with its 95% paired bootstrap "
            "interval in brackets.",
        ),
        _FILES,
    ]
    return "\n\n".join(parts) + "\n\n"


def location_inputs(pools: Collection[str]) -> list[str]:
    """Return the published files the comparison reads: the root card and each pool's four tests."""
    tests = (KNN_DIR, PLACES_DIR, GEO_DIR, GEO_PLACES_DIR)
    return [
        "README.md",
        *(f"{pool}/{test}/{name}" for pool in pools for test in tests for name in TEST_FILES),
    ]


def compare_pools(
    snapshot: Path, names: Collection[str], legends: Mapping[str, Legend]
) -> tuple[dict[str, Located], list[Path]]:
    """Compare every downloaded pool that has the baseline; write its gap tables beside it.

    Return the compared pools and the files written. A pool's eval is the first part of its name.
    """
    pools = {
        name: pool
        for name in names
        if (pool := read_located(snapshot / name, legends[name.split("/", 1)[0]]))
    }
    written = [
        _write_gap(snapshot / name / folder, table)
        for name, pool in pools.items()
        for folder, table in pool.tables()
    ]
    return pools, written


def run_located(
    sets: Sets, legend: Legend, root: Path, *, places: bool, ks: Sequence[int] = KS
) -> list[Path]:
    """Run the baseline on a root's split (``sphere_vectors``) and write it; return the files.

    ``places``: also per place, as for sentences (a photo is its own place).
    """
    report = run_knn(sets, legend=legend, nearest=SphereNearest(), ks=ks)
    summary = {**sets.summary, "nearest_km": nearest_km(report.neighbours)}
    written = _write(root / GEO_DIR, report.predictions, report.metrics, summary)
    if places:
        place = run_places(sets, legend=legend, nearest=SphereNearest(), ks=ks)
        written += _write(root / GEO_PLACES_DIR, place.predictions, place.metrics, place.summary)
    return written


def _write_gap(folder: Path, table: pl.DataFrame) -> Path:
    table.write_parquet(folder / GAP)
    return folder / GAP


def _write(
    folder: Path, predictions: pl.DataFrame, metrics: pl.DataFrame, summary: dict[str, Any]
) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    predictions.write_parquet(folder / PREDICTIONS)
    metrics.write_parquet(folder / METRICS_FILE)
    (folder / SUMMARY).write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return [folder / PREDICTIONS, folder / METRICS_FILE, folder / SUMMARY]


def _cells(name: str, table: pl.DataFrame) -> list[str]:
    level_one = table.filter(pl.col("level") == 1)
    micro = level_one.filter(pl.col("metric") == "micro_f1").row(0, named=True)
    macro = level_one.filter(pl.col("metric") == "macro_f1").row(0, named=True)
    return [f"`{name}`", f"{micro['text']:.3f}", f"{micro['location']:.3f}", _gap(micro), _gap(macro)]


def _gap(row: Mapping[str, float]) -> str:
    return f"{row['gap']:+.3f} [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}]"
