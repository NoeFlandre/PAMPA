import json
import re

import numpy as np
import polars as pl
import pytest
from matplotlib.colors import to_hex, to_rgb
from tables import caption_embeddings

from pampa_photos import layout
from pampa_photos.publish import caption_agreement, card


def _write(root, model: str, platform: str, name: str, frame: pl.DataFrame) -> None:
    folder = root / "caption_embeddings" / model / platform
    folder.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(folder / name)


def _scores(platform: list[str], cosine: list[float], random_pair: list[float] | None = None) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "platform": platform,
            "photo_id": [str(i) for i in range(len(platform))],
            "caption_similarity": cosine,
            "random_pair": random_pair if random_pair is not None else cosine,
        },
        schema=caption_agreement.SCHEMA,
    )


def test_pair_scores_each_photo_against_its_own_and_a_random_other_caption():
    gemma = caption_embeddings([("a", [1.0, 0.0]), ("b", [0.0, 1.0])])
    lfm = caption_embeddings([("a", [1.0, 0.0]), ("b", [0.0, 1.0])])
    found = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    assert found.schema == caption_agreement.SCHEMA
    assert found["caption_similarity"].to_list() == pytest.approx([1.0, 1.0], abs=1e-3)
    # Two photos: a permutation either keeps both (cosine 1) or swaps them (cosine 0), per photo alike.
    assert set(found["random_pair"].round(3).to_list()) <= {0.0, 1.0}


def test_pair_draws_the_same_random_pairs_for_the_same_seed():
    rows = [(str(i), [float(i), 1.0]) for i in range(50)]
    gemma, lfm = caption_embeddings(rows), caption_embeddings(rows[::-1])
    first = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    second = caption_agreement.pair(gemma, lfm, np.random.default_rng(0))
    assert first.equals(second)
    assert first["photo_id"].to_list() == [str(i) for i in range(50)]  # the Gemma file's order


def test_measure_reads_every_platform_and_skips_photos_without_both_captions(tmp_path, steps):
    _write(
        tmp_path,
        layout.GEMMA,
        "flickr",
        "shards-00000-00001.parquet",
        caption_embeddings([("a", [1.0, 0.0])]),
    )
    _write(
        tmp_path, layout.LFM, "flickr", "shards-00000-00001.parquet", caption_embeddings([("a", [1.0, 0.0])])
    )
    wiki = [("w", [0.0, 1.0]), ("only-gemma", [1.0, 0.0])]
    _write(
        tmp_path,
        layout.GEMMA,
        "wikimedia",
        "shards-00000-00000.parquet",
        caption_embeddings(wiki, "wikimedia"),
    )
    _write(
        tmp_path,
        layout.LFM,
        "wikimedia",
        "shards-00000-00000.parquet",
        caption_embeddings(wiki[:1], "wikimedia"),
    )
    found = caption_agreement.measure(tmp_path / "caption_embeddings")
    assert found.select("platform", "photo_id").rows() == [("flickr", "a"), ("wikimedia", "w")]
    assert found["random_pair"].to_list() == pytest.approx([1.0, 1.0], abs=1e-3)
    assert "caption files compared: started" in steps()


def test_measure_is_empty_without_files(tmp_path):
    found = caption_agreement.measure(tmp_path / "caption_embeddings")
    assert found.is_empty()
    assert found.schema == caption_agreement.SCHEMA


def test_by_platform_sorts_platforms_by_their_mean_similarity():
    scores = _scores(["a", "a", "b"], [0.5, 0.7, 0.9], [0.1, 0.3, 0.2])
    table = caption_agreement.by_platform(scores)
    assert table["platform"].to_list() == ["b", "a"]
    row = table.row(1, named=True)
    assert row["photos"] == 2
    assert row["mean"] == pytest.approx(0.6)
    assert row["median"] == pytest.approx(0.6)
    assert row["random_pair_mean"] == pytest.approx(0.2)


def test_summary_round_trips_through_json_into_the_card_placeholders(tmp_path):
    scores = _scores(["flickr", "flickr", "mapillary"], [0.8, 0.9, 0.7], [0.6, 0.7, 0.65])
    path = tmp_path / "caption_agreement.json"
    caption_agreement.write_summary(
        {"revision": "abc", "measured": "2026-12-27", **caption_agreement.summary(scores)}, path
    )
    placeholders = card.agreement_placeholders(json.loads(path.read_text()))
    assert placeholders["agreement_photos"] == "3"
    assert placeholders["agreement_mean"] == "0.800"
    assert placeholders["agreement_random_mean"] == "0.650"
    assert "| flickr | 0.850 | 0.850 |" in placeholders["agreement_table"]


def test_histogram_and_map_are_written(tmp_path):
    scores = _scores(["p"] * 20, list(np.linspace(0.4, 1.0, 20)), list(np.linspace(0.5, 0.8, 20)))
    histogram = caption_agreement.histogram(scores, tmp_path / "histogram.png")
    points = pl.DataFrame(
        {
            "platform": ["p"] * 20,
            "photo_id": [str(i) for i in range(20)],
            "lat": [48.8] * 10 + [-33.9] * 10,
            "lon": [2.3] * 10 + [18.4] * 10,
        }
    )
    world = caption_agreement.similarity_map(scores, points, tmp_path / "map.png")
    assert histogram.stat().st_size > 0
    assert world.stat().st_size > 0


def test_histogram_is_a_wide_short_chart_on_white(tmp_path, monkeypatch):
    """The chart goes in a page column of the preprint: wide, at most 4 in tall, on the white of the page."""
    saved = []
    monkeypatch.setattr(caption_agreement.worldmap, "save", lambda fig, path: saved.append(fig) or path)
    scores = _scores(["p"] * 20, list(np.linspace(0.4, 1.0, 20)), list(np.linspace(0.5, 0.8, 20)))
    caption_agreement.histogram(scores, tmp_path / "histogram.png")
    width, height = saved[0].get_size_inches()
    assert height <= 4 < width
    assert saved[0].get_facecolor()[:3] == (1.0, 1.0, 1.0)


def test_cell_means_keep_only_cells_with_enough_photos():
    scores = _scores(["p"] * 3, [0.2, 0.4, 0.9])
    points = pl.DataFrame(
        {
            "platform": ["p"] * 3,
            "photo_id": ["0", "1", "2"],
            "lat": [10.0, 10.0, -40.0],
            "lon": [5.0, 5.0, 60.0],
        }
    )
    cells = caption_agreement.cell_means(scores, points, min_photos=2)
    assert cells.height == 1
    assert cells["mean"].to_list() == pytest.approx([0.3])


def _figure(monkeypatch, tmp_path, scores: pl.DataFrame):
    """The figure that `histogram` draws for `scores`."""
    saved = []
    monkeypatch.setattr(caption_agreement.worldmap, "save", lambda fig, path: saved.append(fig) or path)
    caption_agreement.histogram(scores, tmp_path / "histogram.png")
    return saved[0]


# One far value, which the axis leaves out, then values from 0.48. The other column starts higher.
WIDE = [0.12, *np.linspace(0.48, 1.0, 3999)]
NARROW = [0.7, *np.linspace(0.62, 0.9, 3999)]


@pytest.mark.parametrize(("same", "random"), [(WIDE, NARROW), (NARROW, WIDE)])
def test_histogram_bins_start_at_the_lowest_value_and_the_axis_leaves_the_far_tail_out(
    tmp_path, monkeypatch, same, random
):
    [ax] = _figure(monkeypatch, tmp_path, _scores(["p"] * 4000, same, random)).axes
    assert ax.get_xlim() == pytest.approx((0.45, 1.0))
    for bars in ax.containers:
        assert len(bars) == 120
        assert bars[0].get_x() == pytest.approx(0.1)
        assert bars[-1].get_x() + bars[-1].get_width() == pytest.approx(1.0)
        assert sum(bar.get_height() for bar in bars) == 4000


def test_histogram_names_its_axes_its_two_series_and_their_means(tmp_path, monkeypatch):
    scores = _scores(["p"] * 4, [0.7, 0.8, 0.8, 0.9], [0.5, 0.6, 0.6, 0.7])
    figure = _figure(monkeypatch, tmp_path, scores)
    [ax] = figure.axes
    assert figure.dpi == caption_agreement.CHART_DPI
    assert ax.get_xlabel() == "Cosine of the Gemma and LFM caption embeddings"
    assert ax.get_ylabel() == "Photos"
    legend = ax.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == ["random pair, same platform", "same photo"]
    assert not legend.get_frame_on()
    dashed, solid = ax.lines
    assert (dashed.get_linestyle(), solid.get_linestyle()) == ("--", "-")
    assert dashed.get_xdata()[0] == pytest.approx(0.6)
    assert solid.get_xdata()[0] == pytest.approx(0.8)
    assert [(text.get_text(), text.xy[0], text.xy[1]) for text in ax.texts] == [
        ("mean 0.600", pytest.approx(0.6), 1.0),
        ("mean 0.800", pytest.approx(0.8), 1.0),
    ]
    assert all(text.xyann[0] < 0 for text in ax.texts)  # left of its line, not over it


def test_histogram_wears_the_colours_of_the_card(tmp_path, monkeypatch):
    figure = _figure(monkeypatch, tmp_path, _scores(["p"] * 4, [0.7, 0.8, 0.8, 0.9], [0.5, 0.6, 0.6, 0.7]))
    [ax] = figure.axes
    grey = caption_agreement.worldmap.TEXT_SECONDARY
    random, same = (bars[0].get_facecolor()[:3] for bars in ax.containers)
    assert random == to_rgb(caption_agreement.RANDOM_COLOUR)
    assert same == to_rgb(caption_agreement.SAME_COLOUR)
    assert all(line.get_color() == caption_agreement.MEAN_COLOUR for line in ax.lines)
    assert all(text.get_color() == caption_agreement.MEAN_COLOUR for text in ax.texts)
    named = [ax.xaxis.label, ax.yaxis.label, *ax.get_xticklabels(), *ax.get_yticklabels()]
    assert {to_hex(text.get_color()) for text in [*named, *ax.get_legend().get_texts()]} == {grey}
    assert not ax.spines["top"].get_visible()
    assert not ax.spines["right"].get_visible()
    assert ax.spines["left"].get_edgecolor()[:3] == to_rgb(caption_agreement.GRID)
    assert {line.get_color() for line in ax.get_ygridlines()} == {caption_agreement.GRID}
    assert all(line.get_visible() for line in ax.get_ygridlines())
    assert not any(line.get_visible() for line in ax.get_xgridlines())  # lines across only


def test_histogram_counts_in_thousands(tmp_path, monkeypatch):
    [ax] = _figure(monkeypatch, tmp_path, _scores(["p"] * 2, [0.7, 0.9], [0.5, 0.6])).axes
    label = ax.yaxis.get_major_formatter()
    assert [label(value, None) for value in (0, 1000, 500_000, 2_000_000)] == ["0", "1k", "500k", "2,000k"]


def test_the_map_colours_run_between_the_2nd_and_98th_percentiles_of_the_cells(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(caption_agreement.worldmap, "range_map", lambda *args: drawn.append(args) or args[-1])
    values = [0.2, 0.5, 0.6, 0.9]
    scores = _scores(["p"] * 20, [v for v in values for _ in range(5)])
    points = scores.select("platform", "photo_id").with_columns(
        lat=pl.Series([10.0 * (i // 5) for i in range(20)]), lon=pl.lit(5.0)
    )
    path = tmp_path / "map.png"

    assert caption_agreement.similarity_map(scores, points, path) == path
    assert caption_agreement.similarity_map(scores.head(5), points, path) == path
    assert caption_agreement.similarity_map(scores.head(0), points, path) == path

    spread, flat, empty = drawn
    assert sorted(spread[1].tolist()) == pytest.approx(values)
    assert spread[2] == pytest.approx(tuple(np.percentile(values, [2, 98])), abs=1e-6)
    assert flat[2] == pytest.approx((0.2, 0.2 + 1e-6), abs=1e-7)  # never an empty range
    assert empty[2] == (0.0, 1.0)
    assert "with at least 5 photos" in spread[3]


def test_measure_draws_the_same_pairs_at_every_run(tmp_path):
    rng = np.random.default_rng(1)
    rows = [(str(i), vector) for i, vector in enumerate(rng.normal(size=(50, 2)).tolist())]
    for model in (layout.GEMMA, layout.LFM):
        _write(tmp_path, model, "flickr", "shards-00000-00001.parquet", caption_embeddings(rows))
    folder = tmp_path / "caption_embeddings"
    assert caption_agreement.measure(folder).equals(caption_agreement.measure(folder))


def test_platforms_with_the_same_mean_go_by_name():
    table = caption_agreement.by_platform(_scores(["b", "a", "c"], [0.5, 0.5, 0.5]))
    assert table["platform"].to_list() == ["a", "b", "c"]


def test_the_summary_is_readable_json_in_a_new_folder(tmp_path):
    path = tmp_path / "new" / "dataset" / "summary.json"
    empty = caption_agreement.summary(_scores([], []))
    caption_agreement.write_summary({"revision": "é", "measured": "2026-12-27", **empty}, path)
    text = path.read_text(encoding="utf-8")
    assert text.startswith('{\n  "revision": "é",\n  "measured": "2026-12-27",\n')
    assert text.endswith("\n}\n")


def test_the_summary_of_no_photos_is_zero():
    empty = caption_agreement.summary(_scores([], []))
    assert empty == {"photos": 0, "mean": 0.0, "random_mean": 0.0, "platforms": []}


def test_the_command_measures_one_revision_and_says_which(tmp_path, monkeypatch, capsys):
    asked = []

    class Hub:
        def revision(self, repo, name):
            asked.append((repo, name))
            return "abc123"

    def download(work, revision):
        asked.append((work, revision))
        return tmp_path

    def download_folders(folders, into, revision):
        asked.append((folders, into, revision))
        (tmp_path / "index").mkdir()
        points = {"platform": ["flickr"], "photo_id": ["0"], "lat": [1.0], "lon": [2.0]}
        pl.DataFrame(points).write_parquet(tmp_path / "index" / "part-00000.parquet")
        return tmp_path

    module, work = caption_agreement, tmp_path / "work"
    monkeypatch.setattr(module.hub, "Hub", Hub)
    monkeypatch.setattr(module.hub, "head", lambda: "refs/pr/4")
    monkeypatch.setattr(module.hub, "download_folders", download_folders)
    monkeypatch.setattr(module.caption_similarity, "download", download)
    monkeypatch.setattr(module, "work_root", lambda: work)
    monkeypatch.setattr(module, "measure", lambda _: _scores(["flickr"], [0.9], [0.5]))
    monkeypatch.setattr(module.maps, "ASSETS", tmp_path / "card" / "assets")
    for drawing in ("histogram", "similarity_map"):
        monkeypatch.setattr(module, drawing, lambda *_: None)
    module.main()
    assert asked == [
        (module.hub.REPO, "refs/pr/4"),
        (work, "abc123"),
        (["index"], work / "caption-agreement-hub", "abc123"),
    ]
    written = json.loads((tmp_path / "card" / layout.CAPTION_AGREEMENT).read_text(encoding="utf-8"))
    assert written["revision"] == "abc123"
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", written["measured"])
    said = capsys.readouterr().out
    assert "caption agreement: 1 photos, mean 0.900, random pairs 0.500" in said
    assert "figures of the agreement: started" in said
