"""The root card: scores side by side, the folders, and the dataset configs."""

import re
from dataclasses import replace

import polars as pl
from pampa_common.skeleton import missing_legends

from pampa_assessment import settings
from pampa_assessment.comparison import (
    Variant,
    render_comparison,
)
from pampa_assessment.comparison.headline import best_pools
from pampa_assessment.configs import TAGS
from pampa_assessment.legend import Legend
from pampa_assessment.scoring import score_prefixes, summarize
from support import configs_of, knn_results, make_results, place_results


def make_variant(
    legend: Legend,
    landuse: str,
    pool: int,
    labelling_round: str = settings.DEFAULT_ROUND,
) -> Variant:
    rows = make_results(legend)
    return Variant(
        landuse=landuse,
        metrics=score_prefixes(rows, legend, prefixes=(1, 3)),
        summary=summarize(rows),
        pool=pool,
        knn=knn_results(),
        places=place_results(),
        labelling_round=labelling_round,
    )


def test_gemma_pool_has_its_own_configs(legend: Legend) -> None:
    gemma = replace(
        make_variant(legend, "yes", 30, labelling_round="gemma4-e4b-p2fb4856"),
        knn=None,
        places=None,
    )
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20), gemma])
    assert "eunis/sentences/yes/gemma4/llm/predictions.parquet" in configs_of(text)["llm_predictions"]


def test_default_yes_predictions_are_the_default_config(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10), make_variant(legend, "no", 20)])
    assert (
        "- config_name: llm_predictions\n  data_files:\n"
        "  - eunis/sentences/no/lfm25/llm/predictions.parquet\n" in text
    )
    assert "  - eunis/sentences/yes/lfm25/llm/predictions.parquet\n  default: true\n" in text
    assert text.count("default: true") == 1


def test_pool_without_knn_lists_only_the_model_configs(legend: Legend) -> None:
    no = replace(make_variant(legend, "no", 20), knn=None, places=None)
    text = render_comparison([make_variant(legend, "yes", 10), no])
    configs = configs_of(text)
    assert "eunis/sentences/no/lfm25/llm/predictions.parquet" in configs["llm_predictions"]
    assert configs["knn_predictions"] == ["eunis/sentences/yes/lfm25/knn/predictions.parquet"]


def test_no_pending_section_when_nothing_is_pending(legend: Legend) -> None:
    assert "## Pending" not in render_comparison([make_variant(legend, "yes", 10)])


def test_no_relevance_table_without_both_pools(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "### Does the land-use label matter?" not in text


def test_card_ends_with_limitations_licence_changelog_and_citation(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    ends = ["## Limitations", "## License", "## Changelog", "## Citation"]
    assert [text.index(section) for section in ends] == sorted(text.index(s) for s in ends)
    assert "open a discussion on this repository" in text
    assert "| v1.2 | 2026-12-09 |" in text
    assert "@misc{flandre2026pampaassessment," in text


def test_a_pool_without_neighbours_has_no_neighbour_rows(legend: Legend) -> None:
    yes = replace(make_variant(legend, "yes", 10), knn=None, places=None)
    assert "Nearest neighbours, k=" not in render_comparison([yes])


def test_the_best_pools_leave_out_the_matched_control_pools(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    matched = replace(
        make_variant(legend, "yes", 10, labelling_round="gemma4-e4b-p2fb4856"),
        sentences="matched",
        metrics=yes.metrics.with_columns(micro_f1=pl.lit(0.9)),
    )

    assert best_pools([yes, matched]) == [("EUNIS habitats, corpus sentences", yes)]


def test_the_card_has_a_size(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 10)])
    assert "\nsize_categories:\n- 1M<n<10M\n" in text.split("\n---\n")[0]


def test_quick_start_filters_on_columns_every_config_has(legend: Legend) -> None:
    quick = (
        render_comparison([make_variant(legend, "yes", 10)])
        .split("## Using the data", 1)[1]
        .split("## Dataset structure", 1)[0]
    )
    filtered = re.findall(r'row\["(\w+)"\]', quick)
    assert filtered
    assert set(filtered) <= set(TAGS)


def test_every_table_and_figure_of_the_card_has_a_legend(legend: Legend) -> None:
    pools = [make_variant(legend, "yes", 10), make_variant(legend, "no", 10)]
    assert missing_legends(render_comparison(pools)) == []


def test_root_card_changelog_lists_every_hub_tag_newest_first(legend: Legend) -> None:
    text = render_comparison([make_variant(legend, "yes", 50)])
    changelog = text.split("## Changelog\n", 1)[1].split("\n## ", 1)[0]
    tags = [
        line.split(" | ")[0].removeprefix("| ") for line in changelog.splitlines() if line.startswith("| v")
    ]

    assert tags == ["v2.2", "v2.1", "v2.0", "v1.4", "v1.3", "v1.2", "v1.1", "v1.0"]
