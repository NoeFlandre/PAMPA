import h3.api.basic_int as h3_int
import numpy as np
import pyarrow as pa

from pampa_photos import layout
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
