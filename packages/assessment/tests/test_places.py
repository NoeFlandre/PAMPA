import numpy as np
import polars as pl
import pytest

from pampa_assessment.legend import Legend
from pampa_assessment.neighbours.knn import build_sets, parent_cell
from pampa_assessment.neighbours.places import bucket, run_places, to_places
from support import cell, nearest_by_dot


def vectors(rows: dict[str, list[float]]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": list(rows),
            "vector": pl.Series(list(rows.values()), dtype=pl.Array(pl.Float32, 2)),
        }
    )


def sentence_pool() -> pl.DataFrame:
    rows = [
        ("a1", "paris", "way/1", "a cafe", [0]),
        ("a2", "paris", "way/1", "a square", [0]),
        ("b1", "paris", "way/2", "a lake", [1101]),
        ("c1", "rome", "way/3", "a bar", [0]),
        ("c2", "rome", "way/3", "a street", [0]),
        ("d1", "rome", "way/4", "a pond", [1101]),
    ]
    return pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "cell": [cell(r[1]) for r in rows],
            "polygon_id": [r[2] for r in rows],
            "text": [r[3] for r in rows],
            "gold_codes": [r[4] for r in rows],
        }
    )


@pytest.mark.parametrize(
    ("count", "name"),
    [(1, "1"), (2, "2-4"), (4, "2-4"), (5, "5-19"), (19, "5-19"), (20, "20+")],
)
def test_bucket_groups_places_by_sentence_count(count: int, name: str) -> None:
    assert bucket(count) == name


def test_to_places_averages_and_renormalises_each_polygon() -> None:
    sentences = pl.DataFrame(
        {
            "polygon_id": ["way/2", "way/1", "way/1"],
            "gold_identifiers": [["SEA"], ["URBAN"], ["URBAN"]],
            "vector": pl.Series([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0]], dtype=pl.Array(pl.Float32, 2)),
        }
    )
    places = to_places(sentences).sort("id")
    assert places["id"].to_list() == ["way/1", "way/2"]
    assert places["sentences"].to_list() == [2, 1]
    assert places["gold_identifiers"].to_list() == [["URBAN"], ["SEA"]]
    first = np.asarray(places["vector"][0])
    assert first == pytest.approx([2**-0.5, 2**-0.5])


def test_run_places_tests_whole_places_against_places_elsewhere(
    legend: Legend,
) -> None:
    pool = sentence_pool()
    stored = vectors(
        {
            "a1": [1.0, 0.0],
            "a2": [0.9, 0.1],
            "b1": [0.0, 1.0],
            "c1": [1.0, 0.0],
            "c2": [0.8, 0.2],
            "d1": [0.1, 0.9],
        }
    )
    rome = parent_cell(cell("rome"))
    sets = build_sets(pool, stored, legend=legend, area=frozenset({rome}))
    report = run_places(sets, legend=legend, nearest=nearest_by_dot, ks=(1, 2))
    best = report.predictions.filter(pl.col("k") == 1).sort("id")
    assert best["id"].to_list() == ["way/3", "way/4"]
    assert best["predicted"].to_list() == [["URBAN"], ["MA211"]]
    assert best["sentences"].to_list() == [2, 1]
    assert report.summary == {"test_places": 2, "train_places": 2}
    groups = report.metrics.filter((pl.col("k") == 1) & (pl.col("level") == 3))
    assert groups.sort("bucket")["bucket"].to_list() == ["1", "2-4", "all"]
    assert groups.filter(pl.col("bucket") == "all")["micro_f1"].to_list() == [1.0]


def test_a_place_whose_vectors_cancel_out_has_a_zero_vector_not_nan() -> None:
    sentences = pl.DataFrame(
        {
            "polygon_id": ["way/1", "way/1"],
            "gold_identifiers": [["URBAN"], ["URBAN"]],
            "vector": pl.Series([[1.0, 0.0], [-1.0, 0.0]], dtype=pl.Array(pl.Float32, 2)),
        }
    )
    assert to_places(sentences)["vector"].to_list() == [[0.0, 0.0]]
