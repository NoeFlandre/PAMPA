from typing import Any

import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pyarrow as pa
import pytest

from pampa_photos import layout
from pampa_photos.caption.caption_embed import DIM
from pampa_photos.publish import caption_pca, maps


def test_thin_cells_weigh_less_in_the_axes_and_are_drawn_fainter():
    counts = np.array([1.0, 6.0, 12.0, 500.0])
    assert maps.cell_weights(counts).tolist() == [1.0, 6.0, 12.0, float(maps.FULL_COUNT)]
    assert np.allclose(maps.cell_alpha(counts), [0.2, 0.4, 0.8, 1.0])  # faded under 15 photos, 0.2 at least


def test_colours_stretch_each_axis_between_its_2nd_and_98th_percentile():
    scores = np.linspace(0.0, 100.0, 101).reshape(-1, 1)
    rgb = caption_pca.maps.rgb_from_scores(scores, caption_pca.LOW, caption_pca.HIGH)
    assert rgb[2, 0] == 0.0
    assert rgb[98, 0] == 1.0
    assert rgb.max() == 1.0
    assert rgb.min() == 0.0


def test_caption_map_is_written_as_a_png(tmp_path):
    cells = np.array([int(h3_int.latlng_to_cell(48.0, 2.0, maps.CELL_RESOLUTION))], dtype=np.uint64)
    colours = np.array([[0.2, 0.4, 0.6, 1.0]])
    path = caption_pca.caption_map(cells, colours, tmp_path / "map.png", "flickr", layout.LFM)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_float_rows_reads_the_rows_of_a_float16_fixed_size_list():

    vectors = np.arange(3 * 4, dtype=np.float16).reshape(3, 4)
    column = pa.chunked_array(
        [pa.FixedSizeListArray.from_arrays(pa.array(vectors.reshape(-1), pa.float16()), 4)]
    )
    rows = maps.float_rows(column, [2, 0], 4)
    assert rows.dtype == np.float32
    assert rows.tolist() == [[8.0, 9.0, 10.0, 11.0], [0.0, 1.0, 2.0, 3.0]]


def test_float_rows_of_no_rows_is_an_empty_matrix():

    column = pa.chunked_array([pa.FixedSizeListArray.from_arrays(pa.array(np.zeros(8), pa.float16()), 4)])
    rows = maps.float_rows(column, [], 4)
    assert rows.shape == (0, 4)


def test_the_map_of_a_source_weighs_and_fades_its_cells_by_their_captions(tmp_path, monkeypatch):
    counts = np.array([1.0, 2.0, 30.0, 40.0, 50.0])
    cells = np.arange(5, dtype=np.uint64)
    means = np.random.default_rng(0).normal(size=(5, 6))
    photos = pl.DataFrame({"h3_cell": np.repeat(cells, counts.astype(int))})
    asked, drawn, sent = [], [], []
    monkeypatch.setattr(maps, "platform_photos", lambda *args: asked.append(args) or photos)
    monkeypatch.setattr(maps, "cell_means", lambda *args: asked.append(args) or (cells, means))
    monkeypatch.setattr(caption_pca, "caption_map", lambda *args: drawn.append(args) or args[2])
    monkeypatch.setattr(caption_pca.hub, "commit", lambda *args: sent.append(args))

    hub: Any = "hub"
    png = caption_pca.run(hub, hub, "flickr", tmp_path, layout.LFM)

    assert png == tmp_path / "lfm3_vl_flickr.png"
    folder = "caption_embeddings/lfm3_vl/flickr/"
    assert asked == [(hub, hub, "flickr"), (hub, hub, photos, folder, DIM)]
    [(drawn_cells, colours, path, *names)] = drawn
    assert (drawn_cells.tolist(), path, names) == (cells.tolist(), png, ["flickr", layout.LFM])
    mean, axes = maps.principal_axes(means, 3, maps.cell_weights(counts))
    assert colours[:, :3] == pytest.approx(maps.rgb_from_scores((means - mean) @ axes, 2, 98))
    assert colours[:, 3] == pytest.approx(maps.cell_alpha(counts))
    hub_path = layout.CAPTION_PCA.format(model=layout.LFM, source="flickr")
    assert sent == [(hub, [(png, hub_path)], [], "Caption PCA of flickr, LFM3-VL-2B captions")]


def test_the_command_says_where_the_map_is(tmp_path, monkeypatch, capsys):
    ran = []
    monkeypatch.setenv("PHOTOS_WORK", str(tmp_path))
    monkeypatch.setattr(caption_pca.hub, "connect", lambda: ("api", "fs"))
    monkeypatch.setattr(caption_pca, "run", lambda *args: ran.append(args) or "map.png")
    caption_pca.main(source="flickr", model=layout.LFM)
    assert ran == [("api", "fs", "flickr", tmp_path, layout.LFM)]
    assert "flickr: map.png" in capsys.readouterr().out
