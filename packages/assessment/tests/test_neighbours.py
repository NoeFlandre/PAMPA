"""The neighbour commands' CPU steps, with the GPU search replaced by an exact dot product."""

import json
from pathlib import Path

import polars as pl
import pytest

from pampa_assessment.cli import hub_io, neighbours
from pampa_assessment.cli.files import SHAPES_FILE, write_atomic
from pampa_assessment.layout import KNN_DIR, PLACES_DIR
from pampa_assessment.legend import load_legend
from support import cell, nearest_by_dot

# 40 texts in each of three places, enough training rows and places for the largest k.
ROWS = [
    (
        f"{place[0]}{index}",
        place,
        f"{place} text {index}",
        [[0], [1101], [1200]][index % 3],
        [index % 2, 1 - index % 2],
    )
    for place in ("paris", "rome", "oslo")
    for index in range(40)
]


@pytest.fixture
def root(tmp_path: Path, legend_table: pl.DataFrame, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A run root (its sample, the sample's vectors and its legend), searched on the CPU."""
    monkeypatch.setattr(neighbours, "GpuNearest", lambda: nearest_by_dot)
    pl.DataFrame(
        {
            "id": [row[0] for row in ROWS],
            "cell": [cell(row[1]) for row in ROWS],
            "polygon_id": [row[0] for row in ROWS],
            "text": [row[2] for row in ROWS],
            "language": ["en"] * len(ROWS),
            "gold_codes": [row[3] for row in ROWS],
        }
    ).write_parquet(tmp_path / "order.parquet")
    pl.DataFrame(
        {
            "id": [row[0] for row in ROWS],
            "vector": pl.Series([row[4] for row in ROWS], dtype=pl.Array(pl.Float32, 2)),
        }
    ).write_parquet(tmp_path / "vectors.parquet")
    legend_table.write_parquet(tmp_path / "legend.parquet")
    return tmp_path


def test_neighbour_sets_split_the_sample_by_region_and_never_read_the_pool(
    root: Path, legend_table: pl.DataFrame
) -> None:
    sample = pl.read_parquet(root / "order.parquet")
    pl.concat([sample, sample.with_columns(pl.col("id") + "-pool", pl.col("text") + " more")]).write_parquet(
        root / "pool.parquet"
    )

    sets = neighbours.neighbour_sets(root, load_legend(legend_table))

    assert sets.test.height + sets.train.height + sets.summary["train_dropped_copies"] == len(ROWS)
    assert sets.summary["test_cells"] == 1
    assert set(sets.test["parent"]).isdisjoint(sets.train["parent"])


def test_knn_writes_its_tables_and_summary(root: Path) -> None:
    neighbours._knn(root)

    folder = root / KNN_DIR
    written = sorted(path.name for path in folder.iterdir())
    assert written == sorted(
        [
            "predictions.parquet",
            "neighbours.parquet",
            "metrics.parquet",
            "regions.parquet",
            "languages.parquet",
            "summary.json",
        ]
    )
    assert json.loads((folder / "summary.json").read_text())["test_cells"] == 1


def test_knn_scores_no_languages_for_a_sample_without_them(root: Path) -> None:
    order = root / "order.parquet"
    pl.read_parquet(order).drop("language").write_parquet(order)

    neighbours._knn(root)

    assert not (root / KNN_DIR / "languages.parquet").exists()
    assert (root / KNN_DIR / "metrics.parquet").exists()


def test_knn_places_writes_its_tables_and_summary(root: Path) -> None:
    neighbours._knn_places(root)

    assert sorted(path.name for path in (root / PLACES_DIR).iterdir()) == [
        "metrics.parquet",
        "predictions.parquet",
        "summary.json",
    ]


def test_sample_shapes_keeps_the_polygons_of_the_sample(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    shapes = pl.DataFrame({"polygon_id": ["p0", "r1"], "geometry": [b"a", b"b"], "x": [1, 2]})
    monkeypatch.setattr(hub_io, "source_files", lambda prefix, _revision: [f"{prefix}part-0.parquet"])
    monkeypatch.setattr(
        hub_io,
        "kept_rows",
        lambda _names, _revision, key, wanted: shapes.filter(pl.col(key).is_in(wanted.implode())),
    )

    neighbours._sample_shapes(root)

    assert pl.read_parquet(root / SHAPES_FILE).to_dict(as_series=False) == {
        "polygon_id": ["p0", "r1"],
        "geometry": [b"a", b"b"],
    }


def test_write_atomic_replaces_the_file_whole(tmp_path):
    path = tmp_path / "status.json"
    path.write_text("{}")
    write_atomic(path, '{"finished": true}')
    assert path.read_text() == '{"finished": true}'
    assert [p.name for p in tmp_path.iterdir()] == ["status.json"]
