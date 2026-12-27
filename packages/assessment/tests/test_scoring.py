import json
from pathlib import Path

import polars as pl

from pampa_assessment import settings
from pampa_assessment.legend import Legend
from pampa_assessment.publish.pools import (
    RunInputs,
    answers_revision,
    finalize,
    operations,
    result_files,
)
from pampa_assessment.score.scoring import (
    language_scores,
    most_frequent_gold,
    score_prefixes,
    summarize,
    top_languages,
)
from support import knn_results, make_results

F1_COLUMNS = ("micro_f1", "macro_f1", "baseline_micro_f1", "baseline_macro_f1")
# Each F1 column has its 95% bootstrap interval in ``<column>_low`` and ``_high``.
INTERVALS = tuple(f"{column}_{end}" for column in F1_COLUMNS for end in ("low", "high"))


def test_most_frequent_gold_breaks_ties_by_name() -> None:
    rows = pl.DataFrame({"gold_identifiers": [["B", "A"], ["A"], ["B"]]})
    assert most_frequent_gold(rows) == ("A", 2 / 3)


def test_most_frequent_gold_is_the_most_common_class_whatever_its_name() -> None:
    rows = pl.DataFrame({"gold_identifiers": [["A", "C"], ["B", "C"], ["C"], ["D"]]})
    assert most_frequent_gold(rows) == ("C", 3 / 4)


def test_score_prefixes_skips_prefixes_the_run_does_not_cover(legend: Legend) -> None:
    metrics = score_prefixes(make_results(legend), legend, prefixes=(1, 3, 5))
    assert sorted(set(metrics["prefix"].to_list())) == [1, 3]
    full = metrics.filter((pl.col("prefix") == 3) & (pl.col("level") == 3)).row(0, named=True)
    assert full["sentences"] == 3
    assert full["truncated"] == 1
    assert full["micro_f1"] == 0.5
    assert full["baseline_micro_f1"] == 1.0


def test_summary_counts_truncation_and_labels(legend: Legend) -> None:
    summary = summarize(make_results(legend))
    assert (summary.sentences, summary.truncated) == (3, 1)
    assert summary.gold_per_sentence == 1.0
    assert summary.predicted_per_sentence == 1 / 3
    assert (summary.baseline_class, summary.baseline_share) == ("MA211", 1.0)


def test_finalize_and_operations_publish_data_metrics_and_map(tmp_path: Path, legend: Legend) -> None:
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    make_results(legend).write_parquet(out_dir / "item-00000.parquet")
    (out_dir / ".item-00001.7.tmp").write_text("")
    final = tmp_path / "final"
    metrics = finalize(out_dir, final, RunInputs(legend, 10, landuse="yes"), prefixes=(3,))
    assert metrics.height == 3
    assert (final / "assets" / "worldmap.png").stat().st_size > 0
    record = json.loads((final / "summary.json").read_text(encoding="utf-8"))
    assert record["model"] == settings.MODEL_ID
    assert record["model_revision"] == settings.MODEL_REVISION
    assert [path.name for path in result_files(out_dir)] == ["item-00000.parquet"]
    assert pl.read_parquet(final / "llm" / "predictions.parquet").height == make_results(legend).height
    paths = [op.path_in_repo for op in operations(final)]
    assert paths == [
        "llm/predictions.parquet",
        "llm/metrics.parquet",
        "summary.json",
        "assets/worldmap.png",
    ]


def test_finalize_records_the_revision_the_answers_were_read_at(tmp_path: Path, legend: Legend) -> None:
    # A rerun finalized after the corpus pin moved keeps its answers' revision.
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    rows = make_results(legend).with_columns(source_revision=pl.lit("a631910c06"))
    rows.write_parquet(out_dir / "item-00000.parquet")
    final = tmp_path / "final"

    finalize(out_dir, final, RunInputs(legend, 10, landuse="yes"), (3,))

    record = json.loads((final / "summary.json").read_text(encoding="utf-8"))
    assert record["source_revision"] == "a631910c06"


def test_finalize_and_operations_publish_the_knn_files(tmp_path: Path, legend: Legend) -> None:
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    make_results(legend).write_parquet(out_dir / "item-00000.parquet")
    knn_dir = tmp_path / "knn"
    knn_dir.mkdir()
    pl.DataFrame({"id": ["a"], "k": [5]}).write_parquet(knn_dir / "predictions.parquet")
    final = tmp_path / "final"
    places_dir = tmp_path / "knn_places"
    places_dir.mkdir()
    pl.DataFrame({"k": [5], "micro_f1": [0.5]}).write_parquet(places_dir / "metrics.parquet")
    inputs = RunInputs(legend, 10, landuse="yes", regions=knn_results().regions)
    finalize(out_dir, final, inputs, prefixes=(3,))
    assert (final / "assets" / "knn_split.png").stat().st_size > 0
    ops = operations(final, [knn_dir, places_dir])
    paths = [op.path_in_repo for op in ops]
    assert "knn/predictions.parquet" in paths
    assert "knn_places/metrics.parquet" in paths
    assert "assets/knn_split.png" in paths


def test_finalize_draws_and_publishes_the_places_map(tmp_path: Path, legend: Legend) -> None:
    from shapely.geometry import box

    out_dir = tmp_path / "results"
    out_dir.mkdir()
    make_results(legend).write_parquet(out_dir / "item-00000.parquet")
    final = tmp_path / "final"
    inputs = RunInputs(legend, 10, landuse="yes", shapes=[box(2.3, 48.8, 2.4, 48.9)])
    finalize(out_dir, final, inputs, prefixes=(3,))
    assert (final / "assets" / "polygons.png").stat().st_size > 0
    assert "assets/polygons.png" in [op.path_in_repo for op in operations(final)]


def test_top_languages_ranks_by_count_then_name() -> None:
    rows = pl.DataFrame({"language": ["deu", "fra", "fra", "ita", "deu", "spa"]})
    assert top_languages(rows, 3) == ["deu", "fra", "ita"]


def test_language_scores_score_each_language_with_the_run_baseline(
    legend: Legend,
) -> None:
    rows = make_results(legend).with_columns(pl.Series("language", ["fra", "fra", "deu"]))
    scores = language_scores(rows, legend, ["fra", "deu", "ita"], "URBAN")
    assert scores["language"].unique(maintain_order=True).to_list() == ["fra", "deu"]
    assert set(scores["baseline"].to_list()) == {"URBAN"}
    fra = scores.filter((pl.col("language") == "fra") & (pl.col("level") == 3))
    assert fra["sentences"].to_list() == [2]


def test_finalize_scores_a_translated_run_per_source_language(tmp_path: Path, legend: Legend) -> None:
    results = tmp_path / "results"
    results.mkdir()
    rows = make_results(legend)
    rows.write_parquet(results / "item-00000.parquet")
    sources = rows.select(
        "id",
        pl.Series("source_text", ["a", "b", "c"]),
        pl.Series("language", ["fra_Latn", "fra_Latn", "deu_Latn"]),
    )
    final = tmp_path / "final"
    inputs = RunInputs(legend, 10, landuse="yes", sentences="translated", sources=sources)
    finalize(results, final, inputs, prefixes=(3,))
    languages = pl.read_parquet(final / "llm" / "languages.parquet")
    assert languages["language"].unique(maintain_order=True).to_list() == [
        "fra_Latn",
        "deu_Latn",
    ]
    assert pl.read_parquet(final / "llm" / "predictions.parquet")["language"].to_list() == [
        "fra_Latn",
        "fra_Latn",
        "deu_Latn",
    ]
    record = json.loads((final / "summary.json").read_text(encoding="utf-8"))
    assert record["sentences"] == "translated"
    assert "llm/languages.parquet" in [op.path_in_repo for op in operations(final)]


def test_a_run_finalized_again_keeps_the_order_of_its_answers(tmp_path: Path, legend: Legend) -> None:
    results, final = tmp_path / "results", tmp_path / "final"
    results.mkdir()
    rows = make_results(legend)
    rows.write_parquet(results / "item-00000.parquet")
    finalize(results, final, RunInputs(legend, 10, landuse="yes"), prefixes=(3,))
    sources = rows.select("id", language=pl.lit("fra_Latn")).reverse()
    finalize(results, final, RunInputs(legend, 10, landuse="yes", sources=sources), prefixes=(3,))
    kept = pl.read_parquet(final / "llm" / "predictions.parquet")
    assert kept.select("id", "language").rows() == [(name, "fra_Latn") for name in ("s0", "s1", "s2")]


def test_model_and_baseline_scores_have_intervals(legend: Legend) -> None:
    metrics = score_prefixes(make_results(legend), legend, prefixes=(3,))

    for row in metrics.iter_rows(named=True):
        for column in F1_COLUMNS:
            assert row[f"{column}_low"] <= row[column] <= row[f"{column}_high"]
    assert set(INTERVALS) <= set(metrics.columns)


def test_answers_of_several_revisions_have_no_one_revision() -> None:
    assert answers_revision(pl.DataFrame({"source_revision": ["a", "a"]})) == "a"
    assert answers_revision(pl.DataFrame({"source_revision": ["a", "b"]})) == ""
    assert answers_revision(pl.DataFrame({"id": ["x"]})) == ""


def test_most_frequent_gold_breaks_a_tie_by_name_whichever_comes_first() -> None:
    rows = pl.DataFrame({"gold_identifiers": [["B"], ["A"]]})
    assert most_frequent_gold(rows) == ("A", 1 / 2)
