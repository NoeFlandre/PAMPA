"""The neighbour commands on a tiny run, searched on the processor. The Hub files are local."""

import json
from collections.abc import Callable
from pathlib import Path

import polars as pl
import pytest
from pampa_common.hub import Hub

from pampa_assessment import settings
from pampa_assessment.cli import hub_io, neighbours
from pampa_assessment.cli.files import SHAPES_FILE, write_atomic
from pampa_assessment.knn import read_vectors, text_keys
from pampa_assessment.layout import KNN_DIR, PLACES_DIR
from pampa_assessment.legend import load_legend
from pampa_assessment.record import RunRecord
from pampa_assessment.search import CpuNearest, GpuNearest
from support import cell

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
def root(tmp_path: Path, legend_table: pl.DataFrame) -> Path:
    """A run root: its sample, the sample's vectors and its legend."""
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
    neighbours._knn(root, "cpu")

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

    neighbours._knn(root, "cpu")

    assert not (root / KNN_DIR / "languages.parquet").exists()
    assert (root / KNN_DIR / "metrics.parquet").exists()


def test_knn_places_writes_its_tables_and_summary(root: Path) -> None:
    neighbours._knn_places(root, "cpu")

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


def test_the_search_runs_on_the_device_asked_for() -> None:
    assert isinstance(neighbours._search("gpu"), GpuNearest)
    assert isinstance(neighbours._search("cpu"), CpuNearest)


@pytest.mark.parametrize(("files", "found"), [(None, {"p0", "p1", "r1"}), (1, {"p0", "p1"})])
def test_knn_vectors_keeps_the_stored_vectors_of_the_sample(
    root: Path, monkeypatch: pytest.MonkeyPatch, files: int | None, found: set[str]
) -> None:
    (root / "variant.json").write_text('{"landuse": "yes"}')
    keys = dict(text_keys(pl.read_parquet(root / "order.parquet")).rows())
    stored = {
        "embeddings/a.parquet": {
            "text_sha256": [keys["p0"], keys["p1"], "other"],
            "vector": [[1.0], [2.0], [3.0]],
        },
        "embeddings/b.parquet": {"text_sha256": [keys["r1"]], "vector": [[4.0]]},
    }

    def kept(names: list[str], revision: str, key: str, wanted: pl.Series) -> pl.DataFrame:
        assert revision == settings.EMBEDDINGS_REVISION
        return pl.concat(pl.DataFrame(stored[name]) for name in names).filter(
            pl.col(key).is_in(wanted.implode())
        )

    monkeypatch.setattr(
        neighbours, "source_files", lambda prefix, _revision: [n for n in stored if n.startswith(prefix)]
    )
    monkeypatch.setattr(neighbours, "kept_rows", kept)

    neighbours._knn_vectors(root, files)

    assert set(read_vectors(root)["id"]) == found


POOL = "eunis/sentences/yes/lfm25"
Publish = Callable[..., Path]


@pytest.fixture
def publish(root: Path, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Publish:
    """Publish the root's run in a local stand-in for the results dataset; return its pool folder."""
    hub_copy = tmp_path_factory.mktemp("hub")

    def snapshot(_: Hub, repo: str, patterns: list[str]) -> Path:
        assert repo == settings.RESULTS_DATASET
        assert all((hub_copy / name).is_file() for name in patterns)
        return hub_copy

    def publish(task: str = "eunis", pool: str = POOL) -> Path:
        folder = hub_copy / pool
        (folder / "llm").mkdir(parents=True)
        answers = pl.read_parquet(root / "order.parquet").with_columns(predicted=pl.lit("URBAN"))
        answers.write_parquet(folder / "llm" / "predictions.parquet")
        record = {
            "landuse": "yes",
            "task": task,
            "labelling_round": "r",
            "source_revision": "abc",
            "summary": {},
        }
        (folder / "summary.json").write_text(json.dumps(record))
        if (root / KNN_DIR).exists():
            (root / KNN_DIR).rename(folder / KNN_DIR)
        return folder

    monkeypatch.setattr(Hub, "snapshot", snapshot)
    return publish


def test_knn_root_rebuilds_the_sample_of_a_published_pool(
    root: Path, legend_table: pl.DataFrame, publish: Publish, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    publish()
    monkeypatch.setattr(neighbours, "eunis_legend", lambda _folder: legend_table)

    neighbours._knn_root(tmp_path / "new", POOL)

    rebuilt = pl.read_parquet(tmp_path / "new" / "order.parquet")
    assert rebuilt.select(sorted(rebuilt.columns)).equals(
        pl.read_parquet(root / "order.parquet").select(sorted(rebuilt.columns))
    )
    assert "predicted" not in rebuilt.columns
    assert "language" in rebuilt.columns
    assert pl.read_parquet(tmp_path / "new" / "legend.parquet").equals(legend_table)
    record = RunRecord.read(tmp_path / "new")
    assert (record.folder, record.labelling_round, record.source_revision) == (POOL, "r", "abc")


def test_knn_root_takes_the_worldcover_legend_for_a_worldcover_pool(publish: Publish, tmp_path: Path) -> None:
    pool = "worldcover/sentences/yes/lfm25"
    publish("worldcover", pool)

    neighbours._knn_root(tmp_path / "new", pool)

    assert "TREE_COVER" in pl.read_parquet(tmp_path / "new" / "legend.parquet")["EUNIS1"].to_list()


def test_knn_compare_finds_a_run_equal_to_itself(
    root: Path, publish: Publish, capsys: pytest.CaptureFixture[str]
) -> None:
    neighbours._knn(root, "cpu")
    publish()
    capsys.readouterr()

    neighbours._knn_compare(root, POOL)

    gaps = json.loads(capsys.readouterr().out)
    assert gaps["found_again"] == 1.0
    assert gaps["similarity_gap_max"] == 0.0

    neighbours._knn(root, "cpu")
    capsys.readouterr()

    neighbours._knn_compare(root, POOL)

    assert "micro_f1" in capsys.readouterr().out
