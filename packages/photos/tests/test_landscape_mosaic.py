import io
import math
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pytest
from fakes import FakeHub
from PIL import Image
from tables import data_shard

from pampa_photos.publish import landscape_mosaic as mosaic


def _jpeg(color=(10, 20, 30), size=(8, 6)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


def _tile(color) -> Image.Image:
    return Image.new("RGB", (mosaic.TILE, mosaic.TILE), color)


def _index_part(rows):
    """An index part: (platform, photo_id, shard or None), each photo with status ok."""
    return pa.table(
        {
            "platform": [p for p, _, _ in rows],
            "photo_id": [i for _, i, _ in rows],
            "shard": [s for _, _, s in rows],
            "status": ["ok" for _ in rows],
            "license": ["CC0" for _ in rows],
        }
    )


def test_score_bands_cover_zero_to_infinity_in_six_bands_with_three_below_the_lowest_threshold():
    bands = mosaic.score_bands((0.3, 0.4, 0.5))
    assert bands == [
        (0.0, pytest.approx(0.1)),
        (pytest.approx(0.1), pytest.approx(0.2)),
        (pytest.approx(0.2), 0.3),
        (0.3, 0.4),
        (0.4, 0.5),
        (0.5, math.inf),
    ]


def test_score_bands_have_no_empty_band_for_a_small_lowest_threshold():
    bands = mosaic.score_bands((0.0006, 0.0012, 0.003))
    assert all(lo < hi for lo, hi in bands)
    assert bands[0][0] == 0.0


def test_band_labels_say_below_between_and_above():
    labels = [mosaic.band_label(b) for b in mosaic.score_bands((0.3, 0.4, 0.5))]
    assert labels == [
        "0 \N{EN DASH} 0.1",
        "0.1 \N{EN DASH} 0.2",
        "0.2 \N{EN DASH} 0.3",
        "0.3 \N{EN DASH} 0.4",
        "0.4 \N{EN DASH} 0.5",
        "≥ 0.5",
    ]


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (0.0, "0"),
        (0.3, "0.3"),
        (0.045, "0.045"),
        (0.01, "0.01"),
        (0.004538, "4.5 \N{MULTIPLICATION SIGN} 10⁻³"),
        (6.6e-08, "6.6 \N{MULTIPLICATION SIGN} 10⁻⁸"),
        (1.0e-05, "1.0 \N{MULTIPLICATION SIGN} 10⁻⁵"),
    ],
)
def test_numbers_are_short_and_small_ones_are_written_as_powers_of_ten(value, text):
    assert mosaic._number(value) == text


def test_the_title_is_the_platform_name():
    assert mosaic.title("wikimedia") == "Wikimedia Commons"
    assert mosaic.title("wildlife_insights") == "Wildlife Insights"


def test_band_label_of_a_band_open_below_says_below():
    assert mosaic.band_label((-math.inf, 0.1)) == "< 0.1"


def test_band_members_include_the_lower_edge_and_not_the_upper_one():
    bands = [(0.1, 0.2), (0.2, 0.3)]
    scores = np.array([0.1, 0.19, 0.2, 0.35])
    assert [m.tolist() for m in mosaic.band_members(scores, bands)] == [[0, 1], [2]]


def test_quantile_rows_are_highest_first_and_centred_on_their_quantile():
    scores = np.arange(10_000) / 10_000
    rows = mosaic.quantile_rows(scores)
    assert rows[0][0].split()[0] == "p99.9"
    assert rows[-1][0].split()[0] == "p5"
    for (label, window), q in zip(rows, mosaic.PREVIEW_QUANTILES[::-1], strict=True):
        centre = round(q * 9999)
        assert centre in window
        assert label.endswith(f"{scores[centre]:.3g}")


def test_quantile_rows_of_no_scores_are_empty():
    rows = mosaic.quantile_rows(np.array([]))
    assert len(rows) == len(mosaic.PREVIEW_QUANTILES)
    assert all(len(window) == 0 for _, window in rows)
    assert [rows[0][0], rows[-1][0]] == ["p99.9", "p5"]


def test_quantile_rows_hold_the_ranks_on_both_sides_of_their_quantile():
    count = 101
    ranks = np.random.default_rng(0).permutation(count)
    rows = mosaic.quantile_rows(ranks / 100)
    half = mosaic.PREVIEW_MIN_HALF_WINDOW
    for (_, window), q in zip(rows, mosaic.PREVIEW_QUANTILES[::-1], strict=True):
        centre = round(q * 100)
        expected = range(max(0, centre - half), min(count, centre + half + 1))
        assert ranks[window].tolist() == list(expected)


def test_sample_takes_up_to_six_members_in_increasing_order():
    rng = np.random.default_rng(0)
    chosen = mosaic.sample(np.arange(100, 110), rng)
    assert len(chosen) == mosaic.SAMPLE
    assert list(chosen) == sorted(chosen)
    assert len(set(chosen)) == mosaic.SAMPLE  # no photo twice
    assert mosaic.sample(np.array([4, 5, 6]), rng).tolist() == [4, 5, 6]
    assert mosaic.sample(np.array([], dtype=np.int64), rng).size == 0


def test_tile_is_a_square_of_the_tile_size_and_none_for_bytes_that_are_no_image():
    tile = mosaic._tile(_jpeg(size=(8, 6)))
    assert tile is not None
    assert tile.size == (mosaic.TILE, mosaic.TILE)
    assert mosaic._tile(b"not an image") is None


def test_draw_puts_one_row_of_tiles_per_band_and_a_grey_gap_for_missing_ones():
    red = (200, 0, 0)
    rows = [("top", [_tile(red)] * mosaic.SAMPLE), ("empty", [])]
    image = mosaic.draw("Flickr", rows)
    assert image.size == (
        mosaic.LABEL_WIDTH + mosaic.SAMPLE * (mosaic.TILE + mosaic.GAP) + mosaic.MARGIN,
        mosaic.HEADER_HEIGHT + 2 * (mosaic.TILE + mosaic.GAP) + mosaic.MARGIN,
    )
    first_tile_x = mosaic.LABEL_WIDTH + 2
    first_row_y = mosaic.HEADER_HEIGHT + 2
    assert image.getpixel((first_tile_x + 10, first_row_y + 10)) == red
    second_row_y = mosaic.HEADER_HEIGHT + mosaic.TILE + mosaic.GAP + 2
    assert image.getpixel((first_tile_x + 10, second_row_y + 10)) == (225, 225, 225)


def test_draw_places_each_tile_in_its_column_and_row():
    colours = [(40 * c, 0, 200) for c in range(mosaic.SAMPLE)]
    image = mosaic.draw("Flickr", [("a", []), ("b", [_tile(c) for c in colours])])
    step = mosaic.TILE + mosaic.GAP
    last = mosaic.TILE - 1
    for row in range(2):
        top = mosaic.HEADER_HEIGHT + row * step
        for column, colour in enumerate(colours):
            left = mosaic.LABEL_WIDTH + column * step
            expected = colour if row else mosaic.EMPTY
            assert image.getpixel((left, top)) == expected
            assert image.getpixel((left + last, top + last)) == expected
            assert image.getpixel((left + last + 1, top)) == (255, 255, 255)
            assert image.getpixel((left, top + last + 1)) == (255, 255, 255)


def test_draw_writes_its_title_its_subtitle_and_a_label_beside_each_row(monkeypatch):
    written = []

    class Pen:
        """Notes each text with its place, colour, font and anchor."""

        def __init__(self, image: Image.Image) -> None:
            pass

        def rectangle(self, *_args, **_options) -> None:
            pass

        def text(self, xy, text, *, fill, font, anchor=None) -> None:
            written.append((text, xy, fill, (*font.getname(), font.size), anchor))

    monkeypatch.setattr(mosaic.ImageDraw, "Draw", Pen)
    mosaic.draw("Flickr", [("top", []), ("low", [])], "Subtitle")
    plain, bold = ("DejaVu Sans", "Book"), ("DejaVu Sans", "Bold")
    label_x = mosaic.LABEL_WIDTH - mosaic.LABEL_PAD
    middle = mosaic.HEADER_HEIGHT + mosaic.TILE // 2
    below_title = mosaic.MARGIN + mosaic.TITLE_SIZE + 12
    assert written == [
        ("Flickr", (mosaic.MARGIN, mosaic.MARGIN), mosaic.INK, (*bold, mosaic.TITLE_SIZE), None),
        ("Subtitle", (mosaic.MARGIN, below_title), mosaic.MUTED, (*plain, mosaic.TEXT_SIZE), None),
        (
            mosaic.LABEL_HEADING,
            (label_x, mosaic.HEADER_HEIGHT - 12),
            mosaic.MUTED,
            (*plain, mosaic.NOTE_SIZE),
            "rs",
        ),
        ("top", (label_x, middle), mosaic.INK, (*plain, mosaic.TEXT_SIZE), "rm"),
        (
            "low",
            (label_x, middle + mosaic.TILE + mosaic.GAP),
            mosaic.INK,
            (*plain, mosaic.TEXT_SIZE),
            "rm",
        ),
    ]


def test_shard_of_maps_each_photo_to_its_shard_and_leaves_missing_ones_empty(hub_root, write_table, tmp_path):
    part = write_table(
        tmp_path / "part.parquet",
        _index_part([("flickr", "1", "flickr/shard-00007.parquet"), ("flickr", "2", None)]),
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    keys = pl.DataFrame({"platform": ["flickr", "flickr", "mapillary"], "photo_id": ["1", "2", "9"]})
    located = mosaic.shard_of(hub, hub, keys)
    assert located.get_column("shard").to_list() == ["flickr/shard-00007.parquet", None, None]


def test_tiles_of_reads_the_images_of_the_photos_it_is_given(hub_root, write_table, tmp_path, steps):
    shard = write_table(
        tmp_path / "shard.parquet",
        data_shard([("flickr", "1", _jpeg((1, 2, 3))), ("flickr", "2", _jpeg((4, 5, 6)))]),
    )
    hub = FakeHub(hub_root, {"data/flickr/shard-00007.parquet": shard})
    located = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["2"], "shard": ["flickr/shard-00007.parquet"]}
    )
    tiles = mosaic.tiles_of(hub, located)
    assert list(tiles) == [("flickr", "2")]
    assert tiles[("flickr", "2")].size == (mosaic.TILE, mosaic.TILE)
    assert "batches of shards read for their images: started, 1 to do" in steps()


def test_tiles_of_reads_every_shard_a_few_at_a_time(hub_root, write_table, monkeypatch):
    monkeypatch.setattr(mosaic, "READ_BATCH", 2)
    names = [f"flickr/shard-{n:05d}.parquet" for n in range(5)]
    for n, name in enumerate(names):
        write_table(hub_root / "data" / name, data_shard([("flickr", str(n), _jpeg())]))
    located = pl.DataFrame({"platform": ["flickr"] * 6, "photo_id": list("01234x"), "shard": [*names, None]})
    assert list(mosaic.tiles_of(FakeHub(hub_root), located)) == [("flickr", str(n)) for n in range(5)]


def test_shown_photos_reads_every_index_part_a_few_at_a_time(hub_root, write_table, monkeypatch):
    monkeypatch.setattr(mosaic, "INDEX_BATCH", 2)
    for n in range(5):
        write_table(hub_root / f"index/part-{n:05d}.parquet", _index_part([("flickr", str(n), None)]))
    hub = FakeHub(hub_root)
    assert mosaic.shown_photos(hub, hub, "flickr")["photo_id"].to_list() == list("01234")


def test_tiles_of_skips_photos_whose_bytes_are_no_image(hub_root, write_table, tmp_path):
    shard = write_table(tmp_path / "shard.parquet", data_shard([("flickr", "1", b"not an image")]))
    hub = FakeHub(hub_root, {"data/flickr/shard-00007.parquet": shard})
    located = pl.DataFrame(
        {"platform": ["flickr"], "photo_id": ["1"], "shard": ["flickr/shard-00007.parquet"]}
    )
    assert mosaic.tiles_of(hub, located) == {}


def test_read_scores_concatenates_the_score_shards_of_a_source(hub_root, write_table, tmp_path):
    first = pl.DataFrame({"platform": ["flickr"], "photo_id": ["1"], "score_landscape": [0.5]})
    # a packed file carries the shard of each row too
    second = pl.DataFrame(
        {
            "platform": ["flickr"],
            "photo_id": ["2"],
            "score_landscape": [0.25],
            "shard": ["flickr/shard-00001"],
        }
    )
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "a.parquet", first.to_arrow()),
        "scores/flickr/shard-00001.parquet": write_table(tmp_path / "b.parquet", second.to_arrow()),
    }
    hub = FakeHub(hub_root, files)
    scores = mosaic.read_scores(hub, hub, "flickr")
    assert sorted(scores.get_column("photo_id").to_list()) == ["1", "2"]


def test_read_scores_of_a_source_without_scores_is_empty(hub_root, steps):
    hub = FakeHub(hub_root)
    assert mosaic.read_scores(hub, hub, "kartaview").height == 0
    assert mosaic.read_scores(hub, hub, "kartaview").columns == ["platform", "photo_id", "score_landscape"]
    assert mosaic.shown_photos(hub, hub, "kartaview").columns == ["platform", "photo_id"]
    assert "score files read: started, 0 to do" in steps()


def test_sampled_rows_show_images_of_the_sampled_photos(hub_root, write_table, tmp_path, monkeypatch):
    monkeypatch.setattr(mosaic, "SAMPLE", 2)
    scored = pl.DataFrame(
        {
            "platform": ["flickr", "flickr", "flickr"],
            "photo_id": ["1", "2", "3"],
            "score_landscape": [0.1, 0.2, 0.3],
        }
    )
    index = write_table(
        tmp_path / "index.parquet",
        _index_part([("flickr", str(i), "flickr/shard-00000.parquet") for i in (1, 2, 3)]),
    )
    shard = write_table(
        tmp_path / "shard.parquet", data_shard([("flickr", str(i), _jpeg()) for i in (1, 2, 3)])
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": index, "data/flickr/shard-00000.parquet": shard})
    rows = [("high", np.array([2])), ("empty", np.array([], dtype=np.int64))]
    drawn = mosaic.sampled_rows(hub, hub, scored, rows)
    assert [label for label, _ in drawn] == ["high", "empty"]
    assert len(drawn[0][1]) == 1
    assert drawn[1][1] == []


def test_sampled_rows_draw_the_same_photos_at_every_run(monkeypatch):
    located = []
    monkeypatch.setattr(mosaic, "shard_of", lambda _api, _fs, keys: located.append(keys))
    monkeypatch.setattr(mosaic, "tiles_of", lambda _fs, _located: {})
    scored = pl.DataFrame({"platform": ["flickr"] * 500, "photo_id": [str(i) for i in range(500)]})
    fake = FakeHub(Path())
    for _ in range(2):
        mosaic.sampled_rows(fake, fake, scored, [("all", np.arange(500))])
    first, second = located
    assert first.height == mosaic.SAMPLE
    assert first.equals(second)


def _flickr_hub(hub_root, write_table, tmp_path) -> FakeHub:
    """A Hub with two scored flickr photos, their index part and their data shard."""
    scores = pl.DataFrame(
        {"platform": ["flickr"] * 2, "photo_id": ["1", "2"], "score_landscape": [0.05, 0.5]}
    )
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "s.parquet", scores.to_arrow()),
        "index/part-00000.parquet": write_table(
            tmp_path / "i.parquet",
            _index_part(
                [("flickr", "1", "flickr/shard-00000.parquet"), ("flickr", "2", "flickr/shard-00000.parquet")]
            ),
        ),
        "data/flickr/shard-00000.parquet": write_table(
            tmp_path / "d.parquet", data_shard([("flickr", "1", _jpeg()), ("flickr", "2", _jpeg())])
        ),
    }
    return FakeHub(hub_root, files)


def test_publish_writes_one_mosaic_per_source_with_its_repo_path(
    hub_root, write_table, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    hub = _flickr_hub(hub_root, write_table, tmp_path)
    drawn = []
    draw = mosaic.draw
    monkeypatch.setattr(mosaic, "draw", lambda title, rows: drawn.append((title, rows)) or draw(title, rows))
    mosaic.publish(hub, hub, tmp_path / "out", {"flickr": (0.1, 0.2, 0.3)})
    written = mosaic.publish(hub, hub, tmp_path / "out", {"flickr": (0.1, 0.2, 0.3)})  # over the first
    title, rows = drawn[-1]
    assert title == "Flickr"
    assert [(label, len(tiles)) for label, tiles in rows] == [
        ("≥ 0.3", 1),  # the photo that scores 0.5, on top
        ("0.2 \N{EN DASH} 0.3", 0),
        ("0.1 \N{EN DASH} 0.2", 0),
        ("0.067 \N{EN DASH} 0.1", 0),
        ("0.033 \N{EN DASH} 0.067", 1),
        ("0 \N{EN DASH} 0.033", 0),
    ]
    assert "flickr: 2 scored photos, 6 bands" in capsys.readouterr().out
    assert [repo for _, repo in written] == ["assets/mosaics/flickr.jpg"]
    local, _ = written[0]
    with Image.open(local) as image:
        assert image.format == "JPEG"


def test_publish_main_commits_the_mosaic_of_one_source(hub_root, write_table, tmp_path, monkeypatch):
    hub = _flickr_hub(hub_root, write_table, tmp_path)
    monkeypatch.setattr(mosaic.hub, "connect", lambda: (hub, hub))
    monkeypatch.setattr(mosaic, "load_thresholds", lambda: {"flickr": (0.1, 0.2, 0.3)})
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path / "work"))

    mosaic.publish_main(source="flickr")

    assert hub.uploads == [("assets/mosaics/flickr.jpg", "Add the landscape score mosaics of flickr")]


def test_publish_main_draws_every_source_unless_one_is_named(tmp_path, monkeypatch):
    asked, commits = [], []

    def publish(_api, _fs, work, _thresholds, sources):
        asked.append((work, sources))
        return [(work / f"{name}.jpg", f"assets/mosaics/{name}.jpg") for name in ("flickr", "wikimedia")]

    monkeypatch.setattr(mosaic.hub, "connect", lambda: ("api", "fs"))
    monkeypatch.setattr(mosaic.hub, "commit", lambda *args: commits.append(args[-1]))
    monkeypatch.setattr(mosaic, "publish", publish)
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    mosaic.publish_main()
    mosaic.publish_main(source="flickr")
    assert asked == [(tmp_path / "mosaics", None), (tmp_path / "mosaics", ["flickr"])]
    assert commits[0] == "Add the landscape score mosaics of flickr, wikimedia"


def test_preview_main_writes_the_previews_into_its_folder(hub_root, write_table, tmp_path, monkeypatch):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    hub = _flickr_hub(hub_root, write_table, tmp_path)
    monkeypatch.setattr(mosaic.hub, "connect", lambda: (hub, hub))

    mosaic.preview_main(out=tmp_path / "previews")

    assert [path.name for path in (tmp_path / "previews").iterdir()] == ["preview_flickr.jpg"]
    assert hub.uploads == []


def test_preview_writes_one_file_per_source(hub_root, write_table, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(mosaic, "PUBLISHED", ("flickr",))
    scores = pl.DataFrame(
        {"platform": ["flickr"] * 3, "photo_id": ["1", "2", "3"], "score_landscape": [0.1, 0.2, 0.3]}
    )
    files = {
        "scores/flickr/shard-00000.parquet": write_table(tmp_path / "s.parquet", scores.to_arrow()),
        "index/part-00000.parquet": write_table(
            tmp_path / "i.parquet",
            _index_part([("flickr", str(i), "flickr/shard-00000.parquet") for i in (1, 2, 3)]),
        ),
        "data/flickr/shard-00000.parquet": write_table(
            tmp_path / "d.parquet", data_shard([("flickr", str(i), _jpeg()) for i in (1, 2, 3)])
        ),
    }
    hub = FakeHub(hub_root, files)
    subtitles = []
    draw = mosaic.draw
    monkeypatch.setattr(mosaic, "draw", lambda *args: subtitles.append(args[2]) or draw(*args))
    out = tmp_path / "new" / "previews"
    mosaic.preview(hub, hub, out)
    paths = mosaic.preview(hub, hub, out)  # over the first
    assert subtitles == ["Photos around quantiles of the score"] * 2
    assert f"flickr: preview written to {out / 'preview_flickr.jpg'}" in capsys.readouterr().out
    assert [p.name for p in paths] == ["preview_flickr.jpg"]
    assert paths[0].is_file()


def test_shown_photos_are_the_index_rows_of_the_source_with_an_image(hub_root, write_table, tmp_path, steps):
    part = write_table(
        tmp_path / "p.parquet",
        {
            "platform": ["inaturalist", "inaturalist", "flickr", "inaturalist"],
            "photo_id": ["1", "2", "3", "4"],
            "status": ["ok", "not_attempted", "ok", "ok"],
            "license": ["CC-BY-NC", "CC-BY-NC", "CC0", "All Rights Reserved"],
        },
    )
    hub = FakeHub(hub_root, {"index/part-00000.parquet": part})
    # a photo whose license does not allow sharing it is never drawn on the card
    assert mosaic.shown_photos(hub, hub, "inaturalist")["photo_id"].to_list() == ["1"]
    assert "batches of index parts read: started, 1 to do" in steps()


def test_with_images_keeps_only_the_scored_photos_that_can_be_shown():
    scored = pl.DataFrame(
        {"platform": ["inaturalist"] * 3, "photo_id": ["1", "2", "3"], "score_landscape": [0.1, 0.2, 0.3]}
    )
    shown = pl.DataFrame({"platform": ["inaturalist"], "photo_id": ["2"]})
    assert mosaic.with_images(scored, shown)["photo_id"].to_list() == ["2"]


def test_the_inaturalist_landscape_subset_has_a_mosaic():
    assert "inaturalist" in mosaic.PUBLISHED
