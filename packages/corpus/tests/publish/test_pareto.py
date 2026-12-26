import polars as pl
import pytest

from pampa_corpus.publish import pareto


def _aggregates(*rows: tuple[str, int, float]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["model_id", "language_count", "balanced_accuracy_macro"], orient="row")


def _models(*rows: tuple[str, int, bool]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["model_id", "parameters", "generative"], orient="row")


def test_points_keep_the_models_with_a_size():
    aggregates = _aggregates(("a", 85, 0.6), ("a@sglang", 85, 0.6), ("b", 85, 0.7))
    models = _models(("a", 100, True), ("b", 200, False))
    points = pareto.points(aggregates, models)
    assert points.to_dicts() == [
        {"model_id": "a", "parameters": 100, "generative": True, "balanced_accuracy": 0.6},
        {"model_id": "b", "parameters": 200, "generative": False, "balanced_accuracy": 0.7},
    ]


def test_a_run_that_missed_a_language_is_refused():
    aggregates = _aggregates(("a", 85, 0.6), ("partial", 15, 0.9), ("other", 84, 0.9))
    with pytest.raises(ValueError, match=r"^runs missing languages: partial, other$"):
        pareto.points(aggregates, _models(("a", 100, True), ("partial", 50, False)))


def test_the_frontier_holds_each_model_no_smaller_one_matches():
    points = pareto.points(
        _aggregates(
            ("small", 85, 0.5), ("worse", 85, 0.5), ("big", 85, 0.8), ("tie", 85, 0.8), ("huge", 85, 0.7)
        ),
        _models(
            ("small", 1, True), ("worse", 2, True), ("big", 3, False), ("tie", 3, True), ("huge", 9, True)
        ),
    )
    assert pareto.frontier(points)["model_id"].to_list() == ["small", "big"]


def test_the_frontier_breaks_a_tie_in_size_by_accuracy_then_name():
    points = pareto.points(
        _aggregates(("b", 85, 0.6), ("a", 85, 0.6), ("c", 85, 0.7)),
        _models(("b", 1, True), ("a", 1, True), ("c", 1, True)),
    )
    assert points["model_id"].to_list() == ["c", "a", "b"]
    assert pareto.frontier(points)["model_id"].to_list() == ["c"]


def test_the_published_sizes_cover_every_benchmarked_checkpoint():
    models = pareto.read_models()
    assert models.height == models["model_id"].n_unique() == 44
    assert models.filter(pl.col("parameters") <= 0).is_empty()
    assert models.filter(pl.col("model_id").str.contains(r"@sglang|\+DSpark")).is_empty()


def test_a_size_is_every_parameter_the_checkpoint_stores_not_its_effective_size():
    models = pareto.read_models()
    gemma = models.filter(pl.col("model_id") == "google/gemma-4-E4B-it")["parameters"].item()
    assert gemma == 7_996_156_490


def test_every_sized_checkpoint_ran_the_whole_benchmark():
    assert "LiquidAI/LFM2.5-Encoder-350M" not in pareto.read_models()["model_id"].to_list()
