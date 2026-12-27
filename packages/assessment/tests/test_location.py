import json
import math
from pathlib import Path

import h3
import numpy as np
import polars as pl
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from pampa_assessment.legend import Legend
from pampa_assessment.neighbours.knn import CARD_K, build_sets, parent_cell, run_knn
from pampa_assessment.neighbours.location import (
    EARTH_RADIUS_KM,
    SphereNearest,
    compare_pools,
    gap,
    kilometres,
    location_inputs,
    nearest_km,
    paired_bootstrap,
    read_located,
    run_located,
    sphere_vectors,
)
from pampa_assessment.neighbours.places import run_places
from pampa_assessment.score.metrics import bootstrap_draws, weighted_f1
from support import cell

PARIS = (48.86, 2.35)
BRUSSELS = (50.85, 4.35)
ROME = (41.90, 12.50)
FLORENCE = (43.77, 11.25)
MADRID = (40.42, -3.70)


def located(rows: list[tuple[str, tuple[float, float], str, str, list[int]]]) -> pl.DataFrame:
    """Return pool rows as a root's pool.parquet holds them: id, H3 cell, polygon, text and gold codes."""
    return pl.DataFrame(
        {
            "id": [r[0] for r in rows],
            "cell": [h3.latlng_to_cell(*r[1], 5) for r in rows],
            "polygon_id": [r[2] for r in rows],
            "text": [r[3] for r in rows],
            "gold_codes": [r[4] for r in rows],
        },
        schema_overrides={"gold_codes": pl.List(pl.Int64)},
    )


def test_sphere_vectors_put_each_row_at_the_centre_of_its_cell() -> None:
    cells = [h3.latlng_to_cell(lat, lon, 5) for lat, lon in [(0.0, 0.0), (0.0, 90.0), (90.0, 0.0)]]
    frame = pl.DataFrame({"id": ["equator", "east", "pole"], "cell": cells})
    vectors = sphere_vectors(frame)
    assert vectors["id"].to_list() == ["equator", "east", "pole"]
    assert vectors["vector"].dtype == pl.Array(pl.Float32, 3)
    points = vectors["vector"].to_numpy()
    assert np.linalg.norm(points, axis=1) == pytest.approx([1.0, 1.0, 1.0])
    # A resolution-5 cell is about 9 km across, under 0.002 of the unit sphere's radius.
    assert points == pytest.approx(np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), abs=2e-3)


def test_sphere_vectors_give_the_rows_of_one_cell_one_point() -> None:
    frame = pl.DataFrame({"id": ["a", "b", "c"], "cell": [cell("paris"), cell("rome"), cell("paris")]})
    points = sphere_vectors(frame)["vector"].to_numpy()
    assert points[0] == pytest.approx(points[2])
    assert points[0] != pytest.approx(points[1])


def test_kilometres_turn_a_cosine_into_a_great_circle_distance() -> None:
    assert kilometres(np.array([1.0, 0.0, -1.0])) == pytest.approx(
        [0.0, EARTH_RADIUS_KM * math.pi / 2, EARTH_RADIUS_KM * math.pi]
    )


def test_kilometres_clip_rounding_above_one() -> None:
    assert kilometres(np.array([1.0000001])) == pytest.approx([0.0])


points = st.tuples(st.floats(-89.0, 89.0), st.floats(-179.0, 179.0))


@settings(max_examples=30, deadline=None)
@given(st.lists(points, min_size=3, max_size=30), st.lists(points, min_size=1, max_size=5))
def test_sphere_nearest_agrees_with_the_exact_cosine_ranking(
    keys: list[tuple[float, float]], queries: list[tuple[float, float]]
) -> None:
    def vectors(rows: list[tuple[float, float]]) -> np.ndarray:
        frame = pl.DataFrame(
            {
                "id": [str(i) for i in range(len(rows))],
                "cell": [h3.latlng_to_cell(*r, 5) for r in rows],
            }
        )
        return sphere_vectors(frame)["vector"].to_numpy().astype(np.float64)

    keyed, asked = vectors(keys), vectors(queries)
    found, similarities = SphereNearest()(asked, keyed, 3)
    exact = asked @ keyed.T
    assert found.shape == similarities.shape == (len(queries), 3)
    assert similarities == pytest.approx(np.take_along_axis(exact, found, axis=1), abs=1e-6)
    assert similarities == pytest.approx(-np.sort(-exact, axis=1)[:, :3], abs=1e-6)


def test_build_sets_by_row_keeps_each_copy_of_a_text_at_its_own_place(legend: Legend) -> None:
    pool = located(
        [
            ("p1", PARIS, "way/1", "Dam in Turkey", [0]),
            ("m1", MADRID, "way/2", "Dam in Turkey", [1101]),
            ("r1", ROME, "way/3", "a square", [0]),
        ]
    )
    rome = parent_cell(pool["cell"][2])
    sets = build_sets(
        pool,
        sphere_vectors(pool),
        legend=legend,
        area=frozenset({rome}),
        by_text=False,
    )
    train = sets.train.sort("id")
    assert train["id"].to_list() == ["m1", "p1"]
    first, second = train["vector"].to_numpy()
    assert not np.allclose(first, second)


def test_location_only_neighbours_are_the_closest_places_whatever_they_say(legend: Legend) -> None:
    pool = located(
        [
            ("b1", BRUSSELS, "way/1", "a canal", [1101]),
            ("n1", FLORENCE, "way/2", "a beach", [0]),
            ("n2", FLORENCE, "way/2", "a pier", [0]),
            ("p1", PARIS, "way/3", "a quiet lake", [1101]),
            ("r1", ROME, "way/4", "a lake", [0]),
        ]
    )
    test_area = frozenset(parent_cell(c) for c in pool.filter(pl.col("id").is_in(["p1", "r1"]))["cell"])
    assert not {parent_cell(c) for c in pool["cell"][:3]} & test_area
    sets = build_sets(pool, sphere_vectors(pool), legend=legend, area=test_area, by_text=False)
    report = run_knn(sets, legend=legend, nearest=SphereNearest(), ks=(1,))
    predicted = dict(zip(report.predictions["id"], report.predictions["predicted"].to_list(), strict=True))
    assert predicted == {"p1": ["MA211"], "r1": ["URBAN"]}
    places = run_places(sets, legend=legend, nearest=SphereNearest(), ks=(1,))
    assert places.predictions.sort("id")["predicted"].to_list() == [["MA211"], ["URBAN"]]


def answers(predicted: list[list[str]], gold: list[list[str]], k: int = CARD_K) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "id": [f"t{i}" for i in range(len(gold))],
            "k": [k] * len(gold),
            "gold_identifiers": gold,
            "predicted": predicted,
        }
    )


def scores(micro: dict[int, float]) -> pl.DataFrame:
    return pl.DataFrame({"k": list(micro), "level": [1] * len(micro), "micro_f1": list(micro.values())})


GOLD = [["URBAN"], ["MA211"], ["URBAN"], ["MA211"]] * 5


def test_gap_is_zero_when_both_methods_answer_alike(legend: Legend) -> None:
    same = answers(GOLD, GOLD)
    table = gap(same, same, legend)
    assert set(table["level"].to_list()) == {1, 2, 3}
    assert set(table["metric"].to_list()) == {"micro_f1", "macro_f1"}
    assert table["gap"].to_list() == pytest.approx([0.0] * table.height)
    assert table["gap_low"].to_list() == pytest.approx([0.0] * table.height)
    assert table["texts"].to_list() == [20] * table.height


def test_gap_compares_both_methods_at_the_card_k_on_the_same_texts(legend: Legend) -> None:
    right = answers(GOLD, GOLD)
    wrong = pl.concat([answers([["URBAN"]] * 20, GOLD), answers([["MA211"]] * 20, GOLD, k=1)])
    table = gap(right, wrong, legend)
    row = table.filter((pl.col("level") == 1) & (pl.col("metric") == "micro_f1")).row(0, named=True)
    assert (row["text_k"], row["location_k"]) == (CARD_K, CARD_K)
    assert row["text"] == pytest.approx(1.0)
    assert row["location"] == pytest.approx(0.5)
    assert row["gap"] == pytest.approx(0.5)
    assert 0 < row["gap_low"] <= row["gap"] <= row["gap_high"]


def test_gap_refuses_answers_on_different_texts(legend: Legend) -> None:
    text = answers(GOLD, GOLD)
    with pytest.raises(ValueError, match="same texts"):
        gap(text, text.head(3), legend)


def test_nearest_km_is_the_median_distance_to_the_closest_neighbour() -> None:
    neighbours = pl.DataFrame({"id": ["a", "b", "c"], "similarities": [[1.0, 0.5], [0.0, -1.0], [1.0, 0.0]]})
    assert nearest_km(neighbours) == pytest.approx(0.0)
    assert nearest_km(neighbours.tail(2)) == pytest.approx(EARTH_RADIUS_KM * math.pi / 4)


def write_answers(folder: Path, predictions: pl.DataFrame, metrics: pl.DataFrame) -> None:
    folder.mkdir(parents=True)
    predictions.write_parquet(folder / "predictions.parquet")
    metrics.write_parquet(folder / "metrics.parquet")


def test_read_located_pairs_each_text_and_place_test_with_its_baseline(
    tmp_path: Path, legend: Legend
) -> None:
    same = answers(GOLD, GOLD)
    for name in ("knn", "location", "knn_places", "location_places"):
        write_answers(tmp_path / name, same, scores({1: 1.0}))
    pool = read_located(tmp_path, legend)
    assert pool is not None
    assert pool.places is not None
    assert pool.texts["gap"].to_list() == pytest.approx([0.0] * pool.texts.height)


def test_read_located_has_no_place_table_without_a_place_test(tmp_path: Path, legend: Legend) -> None:
    same = answers(GOLD, GOLD)
    for name in ("knn", "location"):
        write_answers(tmp_path / name, same, scores({1: 1.0}))
    pool = read_located(tmp_path, legend)
    assert pool is not None
    assert pool.places is None


def test_read_located_skips_a_pool_without_the_baseline(tmp_path: Path, legend: Legend) -> None:
    write_answers(tmp_path / "knn", answers(GOLD, GOLD), scores({1: 1.0}))
    assert read_located(tmp_path, legend) is None


def test_location_inputs_name_every_test_file_of_each_pool() -> None:
    inputs = location_inputs(["eunis/photos/gemma4"])
    assert "eunis/photos/gemma4/knn/predictions.parquet" in inputs
    assert "eunis/photos/gemma4/location_places/metrics.parquet" in inputs
    assert "eunis/photos/gemma4/location/summary.json" in inputs


def test_compare_pools_writes_each_gap_table_beside_its_baseline(tmp_path: Path, legend: Legend) -> None:
    same = answers(GOLD, GOLD)
    done = tmp_path / "eunis" / "photos" / "gemma4"
    for name in ("knn", "location"):
        write_answers(done / name, same, scores({1: 1.0}))
    write_answers(tmp_path / "eunis" / "photos" / "lfm3_vl" / "knn", same, scores({1: 1.0}))
    pools, written = compare_pools(
        tmp_path, ["eunis/photos/gemma4", "eunis/photos/lfm3_vl"], {"eunis": legend}
    )
    assert list(pools) == ["eunis/photos/gemma4"]
    assert written == [done / "location" / "gap.parquet"]
    assert pl.read_parquet(written[0]).height == pools["eunis/photos/gemma4"].texts.height


def capital_pool() -> pl.DataFrame:
    return located(
        [
            ("b1", BRUSSELS, "way/1", "a canal", [1101]),
            ("n1", FLORENCE, "way/2", "a beach", [0]),
            ("p1", PARIS, "way/3", "a quiet lake", [1101]),
            ("r1", ROME, "way/4", "a lake", [0]),
        ]
    )


@pytest.mark.parametrize("folders", [["location", "location_places"], ["location"]])
def test_run_located_writes_the_baseline_of_a_root(
    tmp_path: Path, legend: Legend, folders: list[str]
) -> None:
    pool = capital_pool()
    area = frozenset(parent_cell(c) for c in pool.filter(pl.col("id").is_in(["p1", "r1"]))["cell"])
    sets = build_sets(pool, sphere_vectors(pool), legend=legend, area=area, by_text=False)
    written = run_located(sets, legend, tmp_path, places="location_places" in folders, ks=(1,))
    assert sorted({path.parent.name for path in written}) == folders
    assert {path.name for path in written} == {"predictions.parquet", "metrics.parquet", "summary.json"}
    summary = json.loads((tmp_path / "location" / "summary.json").read_text())
    assert summary["test_sentences"] == 2
    assert summary["nearest_km"] > 100


def test_run_located_can_run_again_and_makes_missing_folders(tmp_path: Path, legend: Legend) -> None:
    pool = capital_pool()
    area = frozenset(parent_cell(c) for c in pool.filter(pl.col("id").is_in(["p1", "r1"]))["cell"])
    sets = build_sets(pool, sphere_vectors(pool), legend=legend, area=area, by_text=False)
    root = tmp_path / "new" / "root"
    first = run_located(sets, legend, root, places=True, ks=(1,))
    assert run_located(sets, legend, root, places=True, ks=(1,)) == first
    assert json.loads((root / "location_places" / "summary.json").read_text())["test_places"] == 2


def test_the_interval_of_a_difference_holds_95_percent_of_the_resamples() -> None:
    """60 right answers of 100 against none: the share right varies as a binomial, 1.96 deviations a side."""
    right = np.arange(100) < 60
    ours = np.stack([right, ~right, ~right], axis=1)[:, :, None].astype(np.float32)
    theirs = np.broadcast_to(np.array([[0], [1], [1]], np.float32), ours.shape)
    point, low, high = paired_bootstrap(ours, theirs)
    np.testing.assert_allclose(point, [[0.6, 0.6], [0, 0]], atol=1e-6)
    side = 1.96 * math.sqrt(0.6 * 0.4 / 100)
    np.testing.assert_allclose([low, high], [[0.6 - side] * 2, [0.6 + side] * 2], atol=0.015)


def test_the_interval_of_a_difference_holds_95_percent_of_the_shared_resamples() -> None:
    random = np.random.default_rng(5)
    ours, theirs = random.integers(0, 2, size=(2, 30, 3, 4)).astype(np.float32)

    _, low, high = paired_bootstrap(ours, theirs)

    gaps = np.concatenate(
        [weighted_f1(ours, draw) - weighted_f1(theirs, draw) for draw in bootstrap_draws(30)]
    )
    np.testing.assert_allclose([low, high], np.quantile(gaps, [0.025, 0.975], axis=0))
