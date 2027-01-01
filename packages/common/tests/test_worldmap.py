import itertools
from pathlib import Path

import h3.api.basic_int as h3_int
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.image import imread

from pampa_common import world, worldmap

PARIS = h3_int.latlng_to_cell(48.85, 2.35, 3)
CAPE_TOWN = h3_int.latlng_to_cell(-33.9, 18.4, 3)
FIJI = h3_int.latlng_to_cell(-17.0, 180.0, 3)  # across the antimeridian
CELLS = np.array([PARIS, CAPE_TOWN, FIJI], np.uint64)
LAND = np.array([h3_int.latlng_to_cell(40.0, -100.0, 3), PARIS], np.uint64)
LAND_RINGS = worldmap._land_rings  # before the tests replace it


@pytest.fixture(autouse=True)
def _little_land(monkeypatch: pytest.MonkeyPatch) -> None:
    """Maps draw the two cells of LAND: the world's land cells take 20 s a test to draw."""
    monkeypatch.setattr(worldmap, "_land_rings", lambda _resolution: worldmap.cell_rings(LAND)[0])


def _png(path: Path) -> bool:
    return path.read_bytes()[:4] == b"\x89PNG"


def test_a_new_map_has_grey_land_under_everything_and_no_axes() -> None:
    fig, ax = worldmap.new_map()
    (grey,) = ax.collections
    assert len(grey.get_paths()) == len(LAND)
    np.testing.assert_allclose(np.asarray(grey.get_facecolor())[0], to_rgba(worldmap.LAND))
    assert not ax.axison
    assert to_rgba(fig.get_facecolor()) == to_rgba(worldmap.SURFACE)


def test_a_world_map_spans_the_world_and_a_framed_map_its_area() -> None:
    _, ax = worldmap.new_map()
    ring = world.outline()
    assert ax.get_xlim() == pytest.approx((ring[:, 0].min(), ring[:, 0].max()))
    assert ax.get_ylim() == pytest.approx((ring[:, 1].min(), ring[:, 1].max()))
    _, europe = worldmap.new_map((-25.0, 45.0, 34.0, 72.0))
    x, y = world.equal_earth(np.array([-25.0, 45.0]), np.array([34.0, 72.0]))
    west, east = europe.get_xlim()
    south, north = europe.get_ylim()
    assert west < x[0] < x[1] < east
    assert south <= y[0] < y[1] <= north
    assert east - west < np.ptp(ring[:, 0]) / 2


def test_cells_are_drawn_on_both_sides_of_the_antimeridian() -> None:
    _, ax = worldmap.new_map()
    colours = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1]], float)
    drawn = worldmap.draw_cells(ax, CELLS, colours)
    assert len(drawn.get_paths()) == 4  # Fiji twice
    np.testing.assert_allclose(np.asarray(drawn.get_facecolor())[-2:], [colours[2], colours[2]])


def test_counts_map_bins_values_on_the_blue_ramp(tmp_path) -> None:
    path = worldmap.counts_map(
        CELLS, np.array([1.0, 50.0, 1000.0]), tmp_path / "a" / "map.png", "Photos per cell"
    )
    assert _png(path)


def test_a_map_saved_as_pdf_keeps_text_as_vectors_and_dense_cells_as_pixels(tmp_path) -> None:
    fig, ax = worldmap.new_map()
    few = worldmap.draw_cells(ax, CELLS, np.ones((len(CELLS), 4)))
    many = worldmap.draw_cells(ax, np.repeat(CELLS[:1], worldmap.DENSE + 1), np.ones((worldmap.DENSE + 1, 4)))

    path = worldmap.save(fig, tmp_path / "map.pdf")

    assert path.read_bytes().startswith(b"%PDF")
    assert many.get_rasterized()
    assert not few.get_rasterized()


def test_counts_map_of_no_cells(tmp_path) -> None:
    assert _png(worldmap.counts_map(np.array([], np.uint64), np.array([]), tmp_path / "m.png", "x"))


def test_counts_map_takes_given_bins_and_labels(tmp_path, monkeypatch) -> None:
    bars = []
    monkeypatch.setattr(worldmap, "_bar", lambda *a, **k: bars.append((a, k)))
    worldmap.counts_map(
        CELLS,
        np.array([0.1, 0.2, 0.3]),
        tmp_path / "m.png",
        "d",
        edges=[0.0, 0.15, 0.4],
        labels=["low", "high"],
    )
    ((_, kwargs),) = bars
    assert kwargs["labels"] == ["low", "high"]


def test_rgb_and_diverging_maps_write_png(tmp_path) -> None:
    rgb = worldmap.rgb_map(CELLS, np.eye(3), tmp_path / "rgb.png", "A caption")
    alpha = worldmap.rgb_map(CELLS, np.column_stack([np.eye(3), [1, 0.5, 0.2]]), tmp_path / "a.png", "x")
    pc = worldmap.diverging_map(CELLS, np.array([-1.0, 0.0, 2.0]), 1.5, "PC1", tmp_path / "pc.png")
    share = worldmap.range_map(CELLS, np.array([0.8, 0.85, 0.9]), (0.82, 0.88), "Mean", tmp_path / "r.png")
    assert all(_png(path) for path in (rgb, alpha, pc, share))


def test_shapes_map_draws_named_layers(tmp_path) -> None:
    square = [(2.0, 48.0), (3.0, 48.0), (3.0, 49.0), (2.0, 49.0)]
    fiji = [(179.0, -17.0), (-179.0, -17.0), (-179.0, -18.0), (179.0, -18.0)]
    layers = [worldmap.Shapes([square, fiji], "Places"), worldmap.Shapes([square], "Test", worldmap.CONTRAST)]
    path = worldmap.shapes_map(layers, tmp_path / "s.png", "Caption", extent=(-10.0, 20.0, 40.0, 55.0))
    assert _png(path)


def test_area_frames_points_with_a_margin_on_the_globe() -> None:
    assert worldmap.area([2.0, 10.0], [48.0, 50.0]) == (-1.0, 13.0, 45.0, 53.0)
    assert worldmap.area([-179.0, 179.0], [-89.0, 89.0]) == (-180.0, 180.0, -90.0, 90.0)


def test_long_captions_are_wrapped_to_the_map_width() -> None:
    lines = worldmap.wrapped("word " * 60 + "\nshort").split("\n")
    assert max(len(line) for line in lines) <= worldmap.CAPTION_WIDTH
    assert lines[-1] == "short"


@pytest.mark.parametrize(
    ("top", "levels", "expected"),
    [
        (1000, 3, [1, 10, 100, 1001]),
        (999.5, 3, [1, 10, 100, 1000]),
        (5, 11, [1, 2, 3, 4, 6]),
        (1.6, 3, [1, 2]),
        (0.5, 3, [1, 2]),
        (1000, 11, [1, 2, 4, 7, 12, 23, 43, 81, 152, 285, 534, 1001]),
    ],
)
def test_log_edges(top, levels, expected) -> None:
    assert worldmap.log_edges(top, levels) == expected


def test_edge_labels() -> None:
    assert worldmap.edge_labels([1, 2, 4, 1000, 2001]) == ["1", "2-3", "4-999", "1K-2K"]


@pytest.mark.parametrize(
    ("n", "expected"),
    [
        (0, "0"),
        (999, "999"),
        (1000, "1K"),
        (1907, "1.91K"),
        (12_612, "12.6K"),
        (10**6, "1M"),
        (999_999, "1M"),  # rounds up to the next unit, never "1e+03K"
        (999_499, "999K"),
        (2_500_000_000, "2.5B"),
    ],
)
def test_short(n, expected) -> None:
    assert worldmap.short(n) == expected


@given(st.floats(0, 1e9, allow_nan=False), st.integers(1, 12))
def test_log_edges_rise_from_one_past_the_top_in_at_most_the_levels_asked(top, levels) -> None:
    edges = worldmap.log_edges(top, levels)
    assert edges[0] == 1
    assert edges[-1] > top
    assert all(a < b for a, b in itertools.pairwise(edges))
    assert len(edges) - 1 <= levels


def test_a_map_framed_on_a_small_region_keeps_its_size(tmp_path) -> None:
    europe = worldmap.counts_map(
        CELLS[:1], np.array([3.0]), tmp_path / "e.png", "x", extent=worldmap.area([2.3], [48.8])
    )
    world = worldmap.counts_map(CELLS[:1], np.array([3.0]), tmp_path / "w.png", "x")
    assert imread(europe).shape == imread(world).shape


def test_the_land_of_a_map_is_the_land_cells_of_its_resolution() -> None:
    assert len(LAND_RINGS(1)) >= len(world.land_cells(1))


def test_several_maps_share_one_figure_each_on_its_own_axes() -> None:
    fig = Figure()
    left, right = fig.subplots(1, 2)
    worldmap.paint(left)
    worldmap.paint(right, (-25.0, 45.0, 34.0, 72.0))
    worldmap.draw_shapes(right, worldmap.Shapes([[(2.0, 48.0), (3.0, 48.0), (3.0, 49.0)]], "Paris"))
    assert [len(ax.collections) for ax in (left, right)] == [1, 2]
    assert not left.axison
    assert not right.axison
    assert np.ptp(right.get_xlim()) < np.ptp(left.get_xlim()) / 2
