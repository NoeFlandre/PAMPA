"""The root card's result charts: what each draws, and that both come out as PNG images."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import polars as pl

from pampa_assessment.card import EVALS
from pampa_assessment.comparison.chart_rows import (
    k_curves,
    landuse_rows,
    short_name,
    signal_points,
    translated_rows,
)
from pampa_assessment.comparison.figures import (
    BY_K_FIGURE,
    HELD_OUT_FIGURE,
    LANDUSE_SERIES,
    TEXTS_FIGURE,
    TEXTS_TITLES,
    by_k_chart,
    by_k_figure,
    card_figures,
    held_out_panels,
    texts_chart,
)
from support import gap_table, make_variant

if TYPE_CHECKING:
    from matplotlib.axes import Axes

    from pampa_assessment.comparison import Variant
    from pampa_assessment.legend import Legend

PNG = b"\x89PNG"
LABELS = "EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels"


def scored(pool: Variant, micro: float) -> Variant:
    """Return ``pool`` with every micro F1 (and its interval) set to ``micro``."""
    return replace(
        pool,
        metrics=pool.metrics.with_columns(
            micro_f1=pl.lit(micro), micro_f1_low=pl.lit(micro), micro_f1_high=pl.lit(micro)
        ),
    )


def test_the_land_use_chart_pairs_the_no_and_yes_pools_of_each_labeller(legend: Legend) -> None:
    yes, no = scored(make_variant(legend, "yes", 10), 0.6), scored(make_variant(legend, "no", 20), 0.4)

    rows = landuse_rows([yes, no])

    assert rows == [
        (
            "EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels",
            [(1.0, 1.0, 1.0), (0.4, 0.4, 0.4), (1.0, 1.0, 1.0), (0.6, 0.6, 0.6)],
        )
    ]
    assert [name for name, *_ in LANDUSE_SERIES][1::2] == ["Does not describe land use", "Describes land use"]


def test_the_translation_chart_pairs_each_run_with_its_english_cells(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    translated = replace(scored(yes, 0.3), sentences="translated")
    matched = replace(scored(yes, 0.5), sentences="matched")

    rows = translated_rows([yes, translated, matched])

    assert rows == [
        (
            "EUNIS habitats, corpus sentences\nLFM2.5-2.6B labels",
            [(1.0, 1.0, 1.0), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (0.3, 0.3, 0.3)],
        )
    ]
    assert translated_rows([yes, translated]) == []


def test_both_charts_come_out_as_png_images(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    pools = [
        yes,
        make_variant(legend, "no", 20),
        replace(yes, sentences="translated"),
        replace(yes, sentences="matched"),
    ]

    figures = card_figures(pools)

    assert list(figures) == [BY_K_FIGURE, TEXTS_FIGURE, HELD_OUT_FIGURE]
    assert all(image.startswith(PNG) for image in figures.values())


def test_the_results_chart_reads_the_model_on_the_held_out_texts_when_scored(legend: Legend) -> None:
    pool = make_variant(legend, "yes", 10)
    scores = {"micro_f1": [0.9], "baseline_micro_f1": [0.2], "macro_f1": [0.5], "baseline_macro_f1": [0.1]}
    held_out = pl.DataFrame({"level": [1], "sentences": [7]} | scores)

    points = signal_points(replace(pool, held_out=held_out), "micro_f1")

    assert (points[0], points[-1]) == ((0.2, 0.2, 0.2), (0.9, 0.9, 0.9))
    assert signal_points(pool, "micro_f1")[-1] != (0.9, 0.9, 0.9)


def test_the_texts_chart_reads_each_pair_on_shared_cells_at_one_mix(legend: Legend) -> None:
    yes, no = make_variant(legend, "yes", 10), make_variant(legend, "no", 20)
    scores = {"micro_f1": [0.7], "baseline_micro_f1": [0.3], "sentences": [40]}
    balanced = [
        pl.DataFrame({"level": [1]} | scores),
        pl.DataFrame({"level": [1]} | scores | {"sentences": [50]}),
    ]
    pools = [replace(yes, balanced=balanced[0]), replace(no, balanced=balanced[1])]

    rows = landuse_rows(pools)

    assert rows[0][1] == [(0.3, 0.3, 0.3), (0.7, 0.7, 0.7), (0.3, 0.3, 0.3), (0.7, 0.7, 0.7)]


def test_a_pool_without_nearest_neighbours_has_no_neighbours_point(legend: Legend) -> None:
    pool = replace(make_variant(legend, "yes", 10), knn=None)

    assert signal_points(pool, "micro_f1")[2] is None


def test_each_row_names_the_labeller_of_its_sentences_or_the_captioner_of_its_photos(legend: Legend) -> None:
    sentences = make_variant(legend, "yes", 10)
    photos = replace(sentences, unit="photo", captioner="gemma4")

    assert short_name(sentences) == "LFM2.5-2.6B labels"
    assert short_name(photos) == "Gemma 4 E4B-it captions"


def test_the_k_chart_draws_both_neighbours_at_every_k_and_the_rest_as_flat_lines(legend: Legend) -> None:
    pool = make_variant(legend, "yes", 10)
    assert pool.knn is not None
    located = pool.knn.metrics.with_columns(micro_f1=pl.col("micro_f1") / 2)
    scores = {"micro_f1": [0.9], "baseline_micro_f1": [0.2], "macro_f1": [0.5], "baseline_macro_f1": [0.1]}
    held_out = pl.DataFrame({"level": [1], "sentences": [7]} | scores)

    majority, location, text, model = k_curves(
        replace(pool, location_metrics=located, held_out=held_out), "micro_f1"
    )

    assert text == [(25, (0.1, 0.1, 0.1)), (50, (0.1, 0.1, 0.1))]
    assert location == [(25, (0.05, 0.05, 0.05)), (50, (0.05, 0.05, 0.05))]
    assert model == [(25, (0.9, 0.9, 0.9)), (50, (0.9, 0.9, 0.9))]
    assert majority == [(25, (0.2, 0.2, 0.2)), (50, (0.2, 0.2, 0.2))]


def test_the_k_chart_leaves_out_what_a_pool_has_not_computed(legend: Legend) -> None:
    pool = make_variant(legend, "yes", 10)

    assert k_curves(pool, "micro_f1")[1] is None
    assert k_curves(replace(pool, knn=None), "micro_f1") == [None, None, None, None]


def test_the_held_out_map_shows_the_best_sentence_pool_of_each_task_worldcover_first(legend: Legend) -> None:
    eunis = scored(make_variant(legend, "yes", 10), 0.6)
    worldcover = replace(scored(make_variant(legend, "no", 20), 0.5), task="worldcover")
    weaker = replace(scored(make_variant(legend, "yes", 30), 0.4), task="worldcover")
    photos = replace(eunis, unit="photo", captioner="gemma4")

    panels = held_out_panels([eunis, worldcover, weaker, photos])

    assert [title for title, _ in panels] == ["(a) WorldCover land cover", "(b) EUNIS habitats"]
    assert worldcover.knn is not None
    assert panels[0][1] is worldcover.knn.regions
    assert held_out_panels([replace(eunis, knn=None)]) == []


def test_the_k_chart_is_one_row_of_panels_for_a_page_width_figure(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    photos = replace(yes, unit="photo", captioner="gemma4")

    image = by_k_figure([yes, photos])
    width, height = int.from_bytes(image[16:20], "big"), int.from_bytes(image[20:24], "big")

    assert height * 3 < width


def test_the_k_chart_is_also_given_as_a_figure_to_save_in_any_format(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)

    figure = by_k_chart([yes])

    assert len(figure.axes) == len(EVALS)
    assert figure.axes[0].get_title(loc="left") == LABELS


def test_the_texts_chart_is_also_given_as_a_figure_to_save_in_any_format(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    pools = [yes, make_variant(legend, "no", 20), replace(yes, sentences="translated")]

    figure = texts_chart(pools)

    assert len(figure.axes) == len(TEXTS_TITLES)


def test_the_two_panels_of_the_texts_chart_use_different_shapes(legend: Legend) -> None:
    yes = make_variant(legend, "yes", 10)
    pools = [
        yes,
        make_variant(legend, "no", 20),
        replace(yes, sentences="translated"),
        replace(yes, sentences="matched"),
    ]

    landuse, translated = texts_chart(pools).axes

    assert _shapes(landuse) == ({"o"}, {"o"})
    assert "language model (dots)" in landuse.get_xlabel()
    assert _shapes(translated) == ({"D"}, {"D"})
    assert "language model (diamonds)" in translated.get_xlabel()


def _shapes(axes: Axes) -> tuple[set[object], set[object]]:
    """Return the language model's marker shapes on a panel and in its legend."""
    legend = axes.get_legend()
    assert legend is not None
    drawn = {line.get_marker() for line in axes.lines if np.size(line.get_xdata()) == 1}
    named = {line.get_marker() for line in legend.get_lines()}
    return {*drawn} - {"|"}, {*named}


def located(legend: Legend, micro: tuple[float, float] = (0.1, 0.06)) -> Variant:
    return replace(make_variant(legend, "yes", 10), location=gap_table(micro, (0.01, 0.02)))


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
