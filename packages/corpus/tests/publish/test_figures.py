from pathlib import Path

import polars as pl
import pytest
from PIL import Image

from pampa_corpus.publish import figures, pareto, stats
from pampa_corpus.translation_benchmark import results


def test_language_bars_writes_png(tmp_path):
    top = pl.DataFrame({"language": ["fra_Latn", "eng_Latn"], "sentences": [10, 5]})
    path = figures.language_bars(top, tmp_path / "languages.png")
    assert path.read_bytes()[:4] == b"\x89PNG"


def test_language_bars_are_short_columns_named_by_code(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    top = pl.DataFrame({"language": ["srp_Cyrl", "srp_Latn"], "sentences": [2_500_000, 5_000]})
    figures.language_bars(top, tmp_path / "languages.png")
    ax = saved[0].axes[0]
    assert ax.get_title(loc="left") == "Sentences per language label (language + script), top 2"
    assert [bar.get_height() for bar in ax.patches] == [2_500_000, 5_000]  # vertical, largest first
    assert [label.get_text() for label in ax.get_xticklabels()] == ["srp_Cyrl", "srp_Latn"]
    assert [text.get_text() for text in ax.texts] == ["2.5M", "5k"]
    assert saved[0].get_size_inches()[1] <= 3.5


def test_the_charts_can_leave_out_their_title_and_be_saved_as_pdf(tmp_path, monkeypatch):
    """The report says in a caption what a chart's title says, and takes vector PDF."""
    saved = []
    monkeypatch.setattr(
        figures, "_save", lambda fig, path: saved.append(fig) or figures.worldmap.save(fig, path)
    )
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [3.0, 50.0, 2e4, 7e6]}))
    top = pl.DataFrame({"language": ["fra_Latn", "eng_Latn"], "sentences": [10, 5]})
    paths = [
        figures.area_histogram(bins, 50.0, tmp_path / "areas.pdf", titled=False),
        figures.language_bars(top, tmp_path / "languages.pdf", titled=False),
    ]
    assert [fig.axes[0].get_title(loc="left") for fig in saved] == ["", ""]
    assert all(path.read_bytes().startswith(b"%PDF") for path in paths)


def test_area_histogram_draws_a_png(tmp_path):
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [3.0, 50.0, 2e4, 7e6]}))
    path = figures.area_histogram(bins, 50.0, tmp_path / "areas.png")
    assert path.read_bytes().startswith(b"\x89PNG")


def test_area_histogram_shows_one_polygon_next_to_a_hundred_thousand(tmp_path, monkeypatch):
    """Both axes are logs: on a linear count axis the few largest polygons are too low to see."""
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    bins = pl.DataFrame(
        {"lower_m2": [1.0, 10.0, 100.0], "upper_m2": [10.0, 100.0, 1000.0], "polygons": [100_000, 0, 1]}
    )
    figures.area_histogram(bins, 5.0, tmp_path / "areas.png")
    ax = saved[0].axes[0]
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    bottom, top = ax.get_ylim()
    assert bottom < 1  # a bin of one polygon has a visible bar
    assert top > 100_000
    assert [label.get_text() for label in ax.get_yticklabels()] == ["1", "10", "100", "1k", "10k", "100k"]
    assert ax.get_ylabel() == "polygons (log scale)"


def test_the_charts_are_on_pure_white(tmp_path):
    """The charts go on a white page (the preprint), so their background is #ffffff, not an off-white."""
    bins = stats.area_histogram(pl.LazyFrame({"area_m2": [3.0, 50.0, 2e4, 7e6]}))
    top = pl.DataFrame({"language": ["fra_Latn", "eng_Latn"], "sentences": [10, 5]})
    for path in (
        figures.area_histogram(bins, 50.0, tmp_path / "areas.png"),
        figures.language_bars(top, tmp_path / "languages.png"),
    ):
        assert Image.open(path).convert("RGB").getpixel((0, 0)) == (255, 255, 255)


def test_pareto_frontier_names_every_frontier_model(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    points = pareto.points(
        pl.DataFrame(
            {
                "model_id": ["org/tiny", "org/low", "org/mid", "org/tie", "org/top", "org/off"],
                "language_count": [85] * 6,
                "balanced_accuracy_macro": [0.5, 0.52, 0.7, 0.71, 0.8, 0.6],
            }
        ),
        pl.DataFrame(
            {
                "model_id": ["org/tiny", "org/low", "org/mid", "org/tie", "org/top", "org/off"],
                "parameters": [1e8, 3e8, 1e9, 2e9, 8e9, 9e9],
                "generative": [False, False, True, True, True, True],
            }
        ),
    )
    figures.pareto_frontier(points, pareto.frontier(points), tmp_path / "pareto.png")
    names = {text.get_text(): text for text in saved[0].axes[0].texts}
    assert {"tiny", "low", "mid", "tie", "top"} <= names.keys()
    assert "off" not in names
    assert names["low"].get_position()[1] > names["tiny"].get_position()[1]  # the larger crowded model on top
    assert names["mid"].get_horizontalalignment() == "right"
    width, height = saved[0].get_size_inches()
    assert height <= 4 < width  # a wide, short figure: it fits a page column without taking half of it


def test_pareto_frontier_names_and_legend_never_overlap(tmp_path, monkeypatch):
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    models = pl.read_csv(pareto.MODELS.read_bytes())
    aggregates = pl.read_csv(Path(__file__).parent / "data" / "relevance_aggregates.csv")
    points = pareto.points(aggregates, models)
    figures.pareto_frontier(points, pareto.frontier(points), tmp_path / "pareto.png")
    fig = saved[0]
    renderer = fig.canvas.get_renderer()
    ax = fig.axes[0]
    boxes = [text.get_window_extent(renderer) for text in ax.texts]
    boxes.append(ax.get_legend().get_window_extent(renderer))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not a.overlaps(b), (a, b)


def _translation_figure(monkeypatch, tmp_path):
    saved = []
    monkeypatch.setattr(figures, "_save", lambda fig, path: saved.append(fig) or path)
    points = pl.read_csv(Path(__file__).parents[1] / "translation_benchmark" / "points.csv")
    points = points.with_columns(chosen=pl.col("model") == "nllb-200-3.3b")
    frontiers = {m: results.frontier(points, m) for m in results.METRICS}
    figures.translation_pareto(points, frontiers, results.METRICS, tmp_path / "t.png")
    return saved[0], points


def test_translation_pareto_has_one_panel_per_metric_better_upward(tmp_path, monkeypatch):
    fig, _ = _translation_figure(monkeypatch, tmp_path)
    chrf, comet, metricx = fig.axes
    assert not chrf.yaxis_inverted()
    assert not comet.yaxis_inverted()
    assert metricx.yaxis_inverted()  # lower is better, so better still points up
    width, height = fig.get_size_inches()
    assert height <= 3.5
    assert width >= 7.5


def test_translation_pareto_names_every_frontier_model_and_nllb(tmp_path, monkeypatch):
    fig, points = _translation_figure(monkeypatch, tmp_path)
    labels = dict(zip(points["model"], points["label"], strict=True))
    for ax, metric in zip(fig.axes, results.METRICS, strict=True):
        frontier = results.frontier(points, metric)["model"].to_list()
        names = {text.get_text() for text in ax.texts}
        assert names == {labels[m] for m in [*frontier, "nllb-200-3.3b"]}


def test_translation_pareto_names_points_and_legend_never_overlap(tmp_path, monkeypatch):
    fig, _ = _translation_figure(monkeypatch, tmp_path)
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for ax in fig.axes for text in ax.texts]
    boxes.append(fig.legends[0].get_window_extent(renderer))
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            assert not a.overlaps(b), (a, b)
    for ax in fig.axes:
        frame = ax.get_window_extent(renderer)
        for text in ax.texts:
            box = text.get_window_extent(renderer)
            assert frame.x0 <= box.x0
            assert box.x1 <= frame.x1
            assert frame.y0 <= box.y0
            assert box.y1 <= frame.y1


def test_translation_pareto_refuses_names_it_cannot_place(tmp_path, monkeypatch):
    monkeypatch.setattr(figures, "_save", lambda fig, path: path)
    points = pl.DataFrame(
        {
            "model": [f"m{i}" for i in range(40)],
            "label": [f"A long model name {i}" for i in range(40)],
            "parameters": [3e9] * 40,
            "chosen": [False] * 40,
        }
        | {metric: [1.0 + i / 1000 for i in range(40)] for metric in results.METRICS}
    )
    with pytest.raises(ValueError, match="no free place to name"):
        figures.translation_pareto(
            points, dict.fromkeys(results.METRICS, points), results.METRICS, tmp_path / "t.png"
        )
