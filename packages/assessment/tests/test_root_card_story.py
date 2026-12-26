"""The root card tells what the evaluation measures: the land signal in a text, not a model's quality."""

from dataclasses import replace
from pathlib import Path

import polars as pl

from pampa_assessment.comparison import Variant, render_comparison
from pampa_assessment.comparison.chart_rows import signal_points
from pampa_assessment.knn import CARD_K
from pampa_assessment.legend import Legend
from pampa_assessment.root_card import (
    SMALL_FILES,
    broken_links,
    hub_variant,
    orphan_figures,
)
from support import knn_results
from test_comparison import make_variant
from test_root_card import write_folder


def gap_table(micro: tuple[float, float], macro: tuple[float, float]) -> pl.DataFrame:
    """A per-text location gap table, as ``location/gap.parquet`` holds it, at level 1."""
    rows = []
    for metric, (text, location) in (("micro_f1", micro), ("macro_f1", macro)):
        gap = text - location
        rows.append(
            {
                "level": 1,
                "metric": metric,
                "text_k": 5,
                "location_k": 5,
                "texts": 2,
                "text": text,
                "location": location,
                "gap": gap,
                "gap_low": gap - 0.01,
                "gap_high": gap + 0.01,
            }
        )
    return pl.DataFrame(rows)


def located(legend: Legend, micro: tuple[float, float] = (0.1, 0.06)) -> Variant:
    return replace(make_variant(legend, "yes", 10), location=gap_table(micro, (0.01, 0.02)))


def section(text: str, heading: str) -> str:
    return text.split(f"\n## {heading}\n", 1)[1].split("\n## ", 1)[0]


def test_the_card_opens_with_the_signal_a_text_carries(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    lead = text.split("# PAMPA Assessment\n", 1)[1].split("\n## ", 1)[0]

    assert "Can a language model" not in text
    assert "signal" in lead
    for word in ("EUNIS", "WorldCover", "nearest neighbours", "language model", "location"):
        assert word in lead


def test_the_figure_intro_names_both_maps(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])

    assert "to the land-cover map at its place" not in text
    assert "the EUNIS habitat and the WorldCover land cover at its place:\n\n![" in text


def test_the_card_goes_from_summary_to_results_to_use_to_method(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    order = [
        "## Results",
        "## What changes the signal",
        "## Using the data",
        "## Dataset structure",
        "## How the evaluation works",
        "## Limitations",
        "## License",
        "## Changelog",
        "## Citation",
    ]
    assert [text.index(f"\n{part}\n") for part in order] == sorted(
        text.index(f"\n{part}\n") for part in order
    )
    for old in ("## Quick start", "## How it works", "## More results", "## Detailed results", "| Pool |"):
        assert old not in text


def test_the_signal_chart_sets_the_text_against_the_majority_class_and_the_location(legend: Legend) -> None:
    majority, location, knn, model = signal_points(located(legend), "micro_f1")

    # Micro F1: location 0.060 (no interval), text kNN 0.100 at its best k.
    assert location == (0.06, 0.06, 0.06)
    assert knn is not None
    assert knn[0] == 0.1
    assert majority == (1.0, 1.0, 1.0)
    assert model == (0.5, 0.0, 1.0)


def test_a_pool_without_the_location_baseline_has_no_location_point(legend: Legend) -> None:
    assert signal_points(make_variant(legend, "yes", 10), "micro_f1")[1] is None


def test_the_takeaways_say_what_the_words_add_to_the_place(legend: Legend) -> None:
    pools = [located(legend), replace(located(legend, (0.3, 0.1)), landuse="no")]
    results = section(render_comparison(pools), "Results")

    assert (
        "**The words add to the place.** Nearest neighbours by text beat nearest neighbours by location "
        "alone on micro F1 in 2 of 2 pools, by +0.040 to +0.200"
    ) in results


def test_the_results_say_the_inputs_are_pinned(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    lead = text.split("# PAMPA Assessment\n", 1)[1].split("\n## Results", 1)[0]

    assert "Corpus `v2.2`" in lead
    assert "photos `v2.0`" in lead
    assert "not recomputed" in lead


def test_the_card_names_the_two_pools_scored_on_an_earlier_corpus(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    yes, no = "`eunis/sentences/yes/lfm25/` uses `v1.3`", "`eunis/sentences/no/lfm25/` uses `v2.1`"

    assert text.count(f"Corpus `v2.2` ({yes} and {no})") == 2
    assert "uses Corpus `v1.3` (revision `a631910`)" in text
    assert "uses Corpus `v2.1` (revision `890a7cc`), not `v2.2`." in text
    assert "folder table" not in text


def test_the_card_no_longer_charts_the_landscape_score(legend: Legend) -> None:
    text = render_comparison(
        [
            replace(
                make_variant(legend, "photos", 50),
                places=None,
                folder="eunis/photos/gemma4/",
                unit="photo",
                captioner="gemma4",
            )
        ]
    )

    assert "assets/landscape" not in text
    assert "tenth of the landscape score" not in text


def test_a_hub_folder_reads_back_its_location_gap(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend, places=False)
    (folder / "location").mkdir()
    gap_table((0.1, 0.06), (0.01, 0.02)).write_parquet(folder / "location" / "gap.parquet")

    pool = hub_variant(folder)

    assert "*/location/gap.parquet" in SMALL_FILES
    assert pool.location is not None
    assert pool.location.height == 2
    assert pool.location_metrics is None


def test_a_hub_folder_reads_back_its_location_scores_at_every_k(tmp_path: Path, legend: Legend) -> None:
    folder = tmp_path / "eunis/sentences/yes/lfm25"
    write_folder(folder, legend, places=False)
    (folder / "location").mkdir()
    knn_results().metrics.write_parquet(folder / "location" / "metrics.parquet")

    pool = hub_variant(folder)

    assert "*/location/metrics.parquet" in SMALL_FILES
    assert pool.location_metrics is not None
    assert sorted(pool.location_metrics["k"].unique()) == [CARD_K, 50]


def test_links_to_missing_files_and_unlinked_figures_are_found() -> None:
    card = (
        "![Hero](assets/pipeline.svg)\n[a](eunis/x/README.md) [b](https://example.org/y.png) [c](#results)\n"
        "![Gone](assets/landscape/scores.png)\n"
    )
    files = [
        "assets/pipeline.svg",
        "eunis/x/README.md",
        "assets/quality/orphan.png",
        "eunis/x/assets/map.png",
    ]

    assert broken_links(card, files) == ["assets/landscape/scores.png"]
    assert orphan_figures(card, files) == ["assets/quality/orphan.png"]


def test_the_tags_describe_the_data_not_a_model_benchmark(legend: Legend) -> None:
    front = render_comparison([make_variant(legend, "yes", 10)]).split("\n---\n", 1)[0]

    assert "llm-evaluation" not in front
    for tag in ("worldcover", "geospatial"):
        assert f"\n- {tag}\n" in front


def test_the_words_takeaway_gives_the_macro_gap_too(legend: Legend) -> None:
    results = section(render_comparison([located(legend)]), "Results")

    assert "on macro F1 by -0.010 to -0.010" in results


def test_no_italics_are_nested_in_a_caption(legend: Legend) -> None:
    results = section(render_comparison([located(legend)]), "Results")

    for line in results.splitlines():
        if line.startswith("*Table:"):
            assert line.count("*") == 2, line


def test_the_results_config_says_the_neighbours_score_only_their_test_texts(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10), make_variant(legend, "no", 20)]
    small, large = (
        replace(pool, knn=replace(pool.knn, metrics=pool.knn.metrics.with_columns(sentences=pl.lit(count))))
        for pool, count in zip(pools, (1_800, 2_000), strict=True)
        if pool.knn is not None
    )

    bullet = (
        section(render_comparison([small, large]), "Using the data").split("- `results`", 1)[1].split("\n")[0]
    )

    assert "`texts` is the whole sample for `llm`" in bullet
    assert "only their test texts or places, those in the 20% of held-out regions" in bullet
    assert "(1,800 to 2,000 texts per pool)" in bullet


def test_the_results_config_says_what_low_and_high_are(legend: Legend) -> None:
    bullet = section(render_comparison([make_variant(legend, "yes", 10)]), "Using the data")

    assert (
        "the ends of their 95% interval (`_low`, `_high`: percentiles of 1,000 bootstrap resamples" in bullet
    )


def test_the_results_config_says_what_labels_counts(legend: Legend) -> None:
    bullet = section(render_comparison([make_variant(legend, "yes", 10)]), "Using the data")

    assert "`labels`, the number of classes macro F1 averages over" in bullet


def test_the_results_define_pools_and_name_the_one_shown_per_eval(legend: Legend) -> None:
    results = section(
        render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20)]), "Results"
    )

    assert "Each eval is run on several *pools*" in results
    assert "**Pools shown:** EUNIS habitats, corpus sentences: *LFM2.5-2.6B, describes land use*." in results


def test_location_only_says_it_votes_like_the_text_neighbours(legend: Legend) -> None:
    method = section(render_comparison([make_variant(legend, "yes", 10)]), "How the evaluation works")

    assert "by the same rule as nearest neighbours by text (a class wins with 50% of the votes" in method
