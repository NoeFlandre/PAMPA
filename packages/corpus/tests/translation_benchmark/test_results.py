import polars as pl
import pytest

from pampa_corpus.translation_benchmark import config, results
from pampa_corpus.translation_benchmark.score import FLAGS


def _row(model, lang, segment, chrf, *, comet=0.8, metricx=3.0, benchmark="flores", failed=False):
    return {
        "model": model,
        "benchmark": benchmark,
        "corpus_lang": lang,
        "segment_id": segment,
        "chrf_pp": chrf,
        "comet22": comet,
        "metricx24": metricx,
        **{flag: failed and flag == "empty" for flag in FLAGS},
    }


def _scores(*rows: dict[str, object]) -> pl.LazyFrame:
    return pl.LazyFrame(list(rows))


def _models(*names: str) -> pl.DataFrame:
    return pl.DataFrame(
        {"model": list(names), "label": [n.upper() for n in names], "parameters": [1e9] * len(names)}
    )


def test_common_keeps_only_segments_every_model_translated():
    rows = [_row("a", "fra_Latn", "1", 50), _row("a", "fra_Latn", "2", 40), _row("b", "fra_Latn", "1", 70)]
    kept = results.common(_scores(*rows)).collect()
    assert sorted(kept["segment_id"].unique()) == ["1"]


def test_common_refuses_a_segment_scored_twice():
    rows = [_row("a", "fra_Latn", "1", 50), _row("a", "fra_Latn", "1", 50)]
    with pytest.raises(ValueError, match="more than once"):
        results.common(_scores(*rows))


def test_points_average_languages_not_segments():
    rows = [_row("a", "fra_Latn", str(i), 90) for i in range(9)] + [_row("a", "deu_Latn", "1", 10)]
    point = results.points(_scores(*rows), _models("a"))
    assert point["chrf_pp"].item() == pytest.approx(50)  # (90 + 10) / 2, not 82
    assert point["languages"].item() == 2


def test_points_ignore_languages_without_a_neural_score():
    rows = [_row("a", "fra_Latn", "1", 50, comet=0.9), _row("a", "yor_Latn", "1", 50, comet=None)]
    assert results.points(_scores(*rows), _models("a"))["comet22"].item() == pytest.approx(0.9)


def test_points_count_failures_and_best_languages():
    rows = [
        _row("a", "fra_Latn", "1", 60, failed=True),
        _row("a", "fra_Latn", "2", 60),
        _row("b", "fra_Latn", "1", 50),
        _row("b", "fra_Latn", "2", 50),
    ]
    points = results.points(_scores(*rows), _models("a", "b"))
    assert points["failures"].to_list() == [0.5, 0.0]
    assert points["best_languages"].to_list() == [1, 0]


def test_points_refuse_a_model_without_a_size():
    with pytest.raises(ValueError, match="without a size: b"):
        results.points(_scores(_row("b", "fra_Latn", "1", 50)), _models("a"))


def test_by_testset_has_one_column_per_test_set():
    rows = [
        _row("a", "fra_Latn", "1", 60, benchmark="wmt22"),
        _row("a", "fra_Latn", "1", 30, benchmark="flores"),
        _row("a", "fra_Latn", "2", 50, benchmark="flores"),
        _row("a", "deu_Latn", "1", 60, benchmark="flores"),
    ]
    table = results.by_testset(_scores(*rows))
    assert table.columns == ["model", "flores", "wmt22"]
    assert table.row(0) == ("a", 50, 60)  # the mean of French (40) and German (60), not of the three segments


def test_frontier_keeps_models_no_smaller_one_beats():
    points = pl.DataFrame(
        {"model": list("abc"), "parameters": [1, 2, 3], "chrf_pp": [50, 40, 60], "metricx24": [5.0, 4.0, 6.0]}
    )
    assert results.frontier(points, "chrf_pp")["model"].to_list() == ["a", "c"]
    assert results.frontier(points, "metricx24")["model"].to_list() == ["a", "b"]  # lower is better


def test_nllb_rank_counts_from_the_best():
    points = pl.DataFrame({"model": ["x", config.NLLB, "y"], "chrf_pp": [70, 60, 50], "metricx24": [3, 2, 1]})
    assert results.nllb_rank(points, "chrf_pp") == 2
    assert results.nllb_rank(points, "metricx24") == 2


def test_read_scores_names_rows_by_their_model_folder(tmp_path):
    folder = tmp_path / "scores" / "org-model" / "flores"
    folder.mkdir(parents=True)
    pl.DataFrame([_row("ignored", "fra_Latn", "1", 50)]).drop("model").write_parquet(
        folder / "flores-000.parquet"
    )
    assert results.read_scores(tmp_path / "scores").collect()["model"].to_list() == ["org-model"]


def test_the_figures_fixture_matches_every_model():
    points = pl.read_csv(__import__("pathlib").Path(__file__).parent / "points.csv")
    assert sorted(points["model"]) == sorted(config.read_models()["model"])
