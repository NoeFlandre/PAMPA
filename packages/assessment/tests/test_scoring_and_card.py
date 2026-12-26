import json
from dataclasses import replace
from pathlib import Path

import polars as pl

from pampa_assessment import settings
from pampa_assessment.card import (
    COLUMNS,
    PlaceResults,
    _levels,
    exhibit,
    knn_section,
    language_table,
    level_counts,
    place_section,
    render,
    results_section,
    results_table,
    takeaway,
)
from pampa_assessment.legend import Legend
from pampa_assessment.pipeline import RESULT_SCHEMA
from pampa_assessment.publish import (
    CardInputs,
    answers_revision,
    finalize,
    operations,
    result_files,
)
from pampa_assessment.scoring import (
    F1_COLUMNS,
    Summary,
    language_scores,
    most_frequent_gold,
    score_prefixes,
    summarize,
    top_languages,
)
from support import full_card, knn_results, make_results, place_results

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


def test_card_explains_task_prompt_results_and_columns(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(1, 3))
    card = render(metrics, summarize(rows), legend, pool=10)
    assert card.startswith("---\n")
    assert "configs:" not in card
    assert "Scores on the first 1 sentences are in `llm/metrics.parquet`." in card
    assert "answers use the 3 most detailed classes" in card
    assert "1 level-3 classes (for example `MA211` Saltmarsh)" in card
    assert "`URBAN`, `MA22`" in card
    assert "at level 1, `MA211` counts as `MA2`" in card
    assert "names fewer classes than the map shows (0.33 against 1.00" in card
    assert "It beats the one-word baseline on micro F1 at no level" in card
    assert "[system]" in card
    assert "FINAL: none" in card
    assert "(3 classes in total, one per line)" in card
    assert ": 10 sentences." in card
    assert "| 33% |" in card
    assert results_table(metrics, 3).count("\n") == 4


def test_every_result_column_is_described() -> None:
    names = [name for group in COLUMNS for name in group.split(", ")]
    assert names == list(RESULT_SCHEMA)


def test_levels_text_names_some_every_or_no_level() -> None:
    assert _levels([]) == "at no level"
    assert _levels([1]) == "at level 1 only"
    assert _levels([1, 2, 3]) == "at every level"


def test_level_counts_follow_the_tree(legend: Legend) -> None:
    assert level_counts(legend) == {1: 2, 2: 2, 3: 1}


def test_card_adds_the_knn_section_only_with_knn_results(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    plain = render(metrics, summarize(rows), legend, pool=10)
    assert "Experiment 2" not in plain
    assert "knn_predictions" not in plain
    card = render(metrics, summarize(rows), legend, pool=10, knn=knn_results())
    assert "knn/predictions.parquet" in card
    assert "## Experiment 2: nearest neighbours per sentence" in card
    assert "Experiment 3" not in card
    assert "1 of 5 hexagons" in card
    assert "1,500 pool sentences" in card
    assert "3 more have no stored embedding" in card
    assert "| 50 | 0.100 | 0.200 | 0.300 | 0.010 | 0.020 | 0.030 |" in card
    assert "| Always `URBAN` | 0.300 | 0.300 | 0.300 | 0.030 | 0.030 | 0.030 |" in card


def test_finalize_and_operations_publish_data_metrics_card_and_map(tmp_path: Path, legend: Legend) -> None:
    out_dir = tmp_path / "results"
    out_dir.mkdir()
    make_results(legend).write_parquet(out_dir / "item-00000.parquet")
    (out_dir / ".item-00001.7.tmp").write_text("")
    final = tmp_path / "final"
    metrics = finalize(out_dir, final, CardInputs(legend, 10, landuse="yes"), prefixes=(3,))
    assert metrics.height == 3
    assert (final / "README.md").exists()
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
        "README.md",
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

    finalize(out_dir, final, CardInputs(legend, 10, landuse="yes"), (3,))

    record = json.loads((final / "summary.json").read_text(encoding="utf-8"))
    assert record["source_revision"] == "a631910c06"
    assert "revision `a631910`." in (final / "README.md").read_text(encoding="utf-8")


def test_card_adds_the_place_section_with_every_k_and_size_group(
    legend: Legend,
) -> None:
    card = full_card(legend)
    assert "configs:" not in card
    assert "## Experiment 3: nearest neighbours per place" in card
    assert "30 test places" in card
    assert "900 places" in card
    assert "| 50 | 0.600 | 0.700 | 0.800 |" in card
    assert "| 2-4 | 20 | 0.350 / 0.550 | 0.600 / 0.800 |" in card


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
    inputs = CardInputs(legend, 10, landuse="yes", knn=knn_results(), places=place_results())
    finalize(out_dir, final, inputs, prefixes=(3,))
    assert (final / "assets" / "knn_split.png").stat().st_size > 0
    assert "Experiment 3" in (final / "README.md").read_text()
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
    inputs = CardInputs(legend, 10, landuse="yes", shapes=[box(2.3, 48.8, 2.4, 48.9)])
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
    inputs = CardInputs(legend, 10, landuse="yes", sentences="translated", sources=sources)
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
    card = (final / "README.md").read_text(encoding="utf-8")
    assert "LFM2.5-2.6B, describes land use, translated" in card
    assert "machine-translated into English with NLLB-200" in card
    assert "### By source language" in card
    assert "| `fra_Latn` | 2 |" in card
    record = json.loads((final / "summary.json").read_text(encoding="utf-8"))
    assert record["sentences"] == "translated"
    assert "llm/languages.parquet" in [op.path_in_repo for op in operations(final)]


def test_english_runs_have_no_language_section(legend: Legend) -> None:
    rows = make_results(legend)
    metrics = score_prefixes(rows, legend, prefixes=(3,))
    card = render(metrics, summarize(rows), legend, pool=10, sentences="matched")
    assert "English in the translated cells" in card
    assert "By source language" not in card


def test_model_and_baseline_scores_have_intervals(legend: Legend) -> None:
    metrics = score_prefixes(make_results(legend), legend, prefixes=(3,))

    for row in metrics.iter_rows(named=True):
        for column in F1_COLUMNS:
            assert row[f"{column}_low"] <= row[column] <= row[f"{column}_high"]
    assert set(INTERVALS) <= set(metrics.columns)


def test_card_tables_show_each_score_with_its_interval(legend: Legend) -> None:
    metrics = score_prefixes(make_results(legend), legend, prefixes=(3,))

    table = results_table(metrics, 3)

    assert "| 3 | 0.500 [0.000, 1.000] | 0.500 [0.000, 1.000] | 1.000 [1.000, 1.000] |" in table


def test_scores_without_intervals_are_shown_bare(legend: Legend) -> None:
    metrics = score_prefixes(make_results(legend), legend, prefixes=(3,))

    table = results_table(metrics.drop(INTERVALS), 3)

    assert "| 3 | 0.500 | 0.500 | 1.000 |" in table


def test_the_takeaway_reads_the_full_run_and_names_the_levels_won() -> None:
    wins = {"baseline_micro_f1": 0.3, "baseline_macro_f1": 0.3}
    metrics = pl.DataFrame(
        [
            {"prefix": 10, "level": 1, "micro_f1": 0.1, "macro_f1": 0.1, **wins},
            {"prefix": 100, "level": 1, "micro_f1": 0.4, "macro_f1": 0.4, **wins},
            {"prefix": 100, "level": 2, "micro_f1": 0.4, "macro_f1": 0.3, **wins},
            {"prefix": 100, "level": 3, "micro_f1": 0.2, "macro_f1": 0.5, **wins},
        ]
    )
    summary = Summary(100, 0, 1.0, 2.5, "URBAN", 0.5)
    assert takeaway(metrics, summary, "caption") == (
        "the model names more classes than the map shows (2.50 against 1.00 per caption). "
        "It beats the one-word baseline on micro F1 at level 1 and 2 only and on macro F1 at level 1 and 3 "
        "only. Macro F1 favours the model because the baseline never names a rare class."
    )


def test_every_smaller_sample_is_named(legend: Legend) -> None:
    rows = make_results(legend)
    text = results_section(score_prefixes(rows, legend, prefixes=(1, 2, 3)), summarize(rows))
    assert text.endswith("Scores on the first 1 and 2 sentences are in `llm/metrics.parquet`.")


def test_an_exhibit_calls_an_image_a_figure_and_a_table_a_table() -> None:
    assert exhibit("Intro:", "\n![Map](map.png)\n", "a map.") == (
        "Intro:\n\n![Map](map.png)\n\n*Figure: a map.*"
    )
    assert exhibit("Intro:", "| a |", "one row.") == "Intro:\n\n| a |\n\n*Table: one row.*"


def test_the_neighbour_section_counts_from_the_scores_when_the_run_kept_no_counts() -> None:
    results = knn_results()
    section = knn_section(replace(results, summary={}), "caption", numbered=False)
    assert "\n## Nearest neighbours per caption\n" in section
    assert "each test caption takes the classes of the most similar captions **from" in section
    assert ". 1 of 2 hexagons (" in section
    assert "- **Test:** the 2 captions of the sample that lie in test regions.\n" in section
    assert "cosine between the photo dataset's caption embeddings (" in section


def test_the_neighbour_section_prefers_the_counts_of_the_run() -> None:
    counts = {**knn_results().summary, "test_sentences": 1200, "test_without_vector": 1300}
    section = knn_section(replace(knn_results(), summary=counts))
    assert "takes the habitat classes of the most similar sentences" in section
    assert (
        "- **Test:** the 1,200 sentences of experiment 1 that lie in test regions. "
        "1,300 test sentences have no stored embedding and are left out.\n"
    ) in section


def test_the_place_section_counts_from_the_scores_when_the_run_kept_no_counts() -> None:
    section = place_section(replace(place_results(), summary={}), numbered=False)
    assert "\n## Nearest neighbours per place\n" in section
    assert "The same test as the test above, but per place" in section
    assert "- **Test:** the 30 test places are the polygons" in section
    assert "- **Neighbours:** the places in the other regions, built" in section
    counted = place_section(PlaceResults(place_results().metrics, {"test_places": 1500}))
    assert "- **Test:** the 1,500 test places are the polygons" in counted


def test_the_language_table_keeps_the_order_and_the_counts_of_the_scores(legend: Legend) -> None:
    rows = make_results(legend).with_columns(pl.Series("language", ["fra", "fra", "deu"]))
    scores = language_scores(rows, legend, ["fra", "deu"], "URBAN").drop(INTERVALS)
    lines = language_table(scores, (1,)).splitlines()
    assert lines[0] == "| Language | Sentences | L1 micro F1 | L1 macro F1 |"
    assert [line.split(" | ")[:2] for line in lines[2:]] == [["| `fra`", "2"], ["| `deu`", "1"]]


def test_answers_of_several_revisions_have_no_one_revision() -> None:
    assert answers_revision(pl.DataFrame({"source_revision": ["a", "a"]})) == "a"
    assert answers_revision(pl.DataFrame({"source_revision": ["a", "b"]})) == ""
    assert answers_revision(pl.DataFrame({"id": ["x"]})) == ""
