"""EUNIS labels from the raster: polygons (shares, centroid fallback) and points."""

from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from shapely.geometry import Polygon, box

from pampa_assessment.prepare.labelling import (
    NODATA,
    WGS84,
    _boxes_overlap,
    _inside,
    centroid_label,
    label_polygon,
    point_codes,
    polygon_shares,
)
from support import RASTER_CRS, write_raster


@pytest.fixture
def raster_path(tmp_path: Path) -> Path:
    """A 10 by 10 raster, 1 unit pixels, origin at (0, 10): codes 1 left, 2 right."""
    data = np.full((10, 10), 2, dtype=np.uint16)
    data[:, :5] = 1
    data[0, 0] = NODATA
    return write_raster(tmp_path / "eunis.tif", data)


def test_polygon_over_one_class_has_that_class_alone(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        label = polygon_shares(box(0.5, 0.5, 4.5, 9.5), src)
    assert label.method == "polygon"
    assert label.codes == (1,)
    assert label.shares == (1.0,)


def test_polygon_over_two_classes_shares_and_dominant(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        label = polygon_shares(box(0.5, 0.5, 8.5, 9.5), src)
    assert label.codes == (1, 2)
    assert sum(label.shares) == pytest.approx(1.0)
    assert label.shares == pytest.approx((0.5, 0.5))


def test_polygon_with_no_pixel_centre_falls_back_to_its_centroid(
    raster_path: Path,
) -> None:
    import rasterio

    tiny = box(7.1, 7.1, 7.2, 7.2)
    with rasterio.open(raster_path) as src:
        label = label_polygon(tiny, src)
    assert label.method == "centroid"
    assert label.codes == (2,)
    assert label.shares == (1.0,)


def test_polygon_on_nodata_only_is_all_nodata(raster_path: Path) -> None:
    import rasterio

    nodata_pixel = box(0.1, 9.1, 0.9, 9.9)
    with rasterio.open(raster_path) as src:
        label = label_polygon(nodata_pixel, src)
    assert label.reason == "all_nodata"
    assert label.method is None


def test_polygon_outside_the_raster_has_no_label(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        label = label_polygon(box(20, 20, 21, 21), src)
    assert label.reason == "bounding_box_no_overlap"


def test_centroid_outside_the_raster_is_reported(raster_path: Path) -> None:
    import rasterio
    from shapely.geometry import Point

    with rasterio.open(raster_path) as src:
        label = centroid_label(Point(-1, 5), src)
    assert label.reason == "centroid_outside_raster"


def test_centroid_on_nodata_is_reported(raster_path: Path) -> None:
    import rasterio
    from shapely.geometry import Point

    with rasterio.open(raster_path) as src:
        label = centroid_label(Point(0.5, 9.5), src)
    assert label.reason == "nodata"


def test_point_codes_read_the_pixel_under_each_point(raster_path: Path) -> None:
    from pyproj import Transformer

    back = Transformer.from_crs(RASTER_CRS, WGS84, always_xy=True).transform
    left_lon, left_lat = back(2.5, 5.5)  # pixel column 2, row 4: code 1
    right_lon, right_lat = back(7.5, 5.5)  # column 7: code 2
    nodata_lon, nodata_lat = back(0.5, 9.5)  # top-left pixel: nodata
    outside_lon, outside_lat = back(50.0, 50.0)
    codes = point_codes(
        [left_lon, right_lon, nodata_lon, outside_lon],
        [left_lat, right_lat, nodata_lat, outside_lat],
        raster_path,
    )
    assert codes == [1, 2, None, None]


def test_point_codes_with_no_points_inside_returns_nones(raster_path: Path) -> None:
    assert point_codes([0.0], [0.0], raster_path) == [None]


def test_label_table_has_the_layout_of_the_corpus_polygon_labels() -> None:
    from pampa_assessment.prepare.labelling import Label, label_table

    labels = [
        Label(codes=(10, 30), shares=(0.25, 0.75), method="polygon"),
        Label(codes=(30,), shares=(1.0,), method="centroid"),
        Label(reason="all_nodata"),
        Label(reason="bounding_box_no_overlap"),
    ]
    table = label_table(["way/1", "way/2", "way/3", "relation/4"], labels, "wc", {10: "Trees", 30: "Grass"})
    assert table.columns == [
        "polygon_id",
        "overlaps_raster",
        "wc_code",
        "wc_shares",
        "max_wc_share_code",
        "max_wc_share_label",
        "label_method",
        "unlabelled_reason",
    ]
    assert table["overlaps_raster"].to_list() == [True, True, True, False]
    assert table["wc_code"].to_list() == [[10, 30], [30], None, None]
    assert table["wc_shares"].to_list() == [[0.25, 0.75], [1.0], None, None]
    assert table["max_wc_share_code"].to_list() == [30, 30, None, None]
    assert table["max_wc_share_label"].to_list() == ["Grass", "Grass", None, None]
    assert table["label_method"].to_list() == ["polygon", "centroid", None, None]
    assert table["unlabelled_reason"].to_list() == [None, None, "all_nodata", "bounding_box_no_overlap"]


def test_label_table_breaks_a_tie_on_the_lowest_code() -> None:
    from pampa_assessment.prepare.labelling import Label, label_table

    table = label_table(
        ["way/1"], [Label(codes=(20, 40), shares=(0.5, 0.5), method="polygon")], "x", {20: "a", 40: "b"}
    )
    assert table["max_x_share_code"].to_list() == [20]


def test_a_point_on_an_edge_belongs_to_the_pixel_it_opens() -> None:
    """The west and north edges are inside the raster, the east and south ones are not."""
    from rasterio.coords import BoundingBox

    bounds = BoundingBox(left=0, bottom=0, right=10, top=10)
    assert _inside(0, 5, bounds)
    assert _inside(5, 10, bounds)
    assert not _inside(10, 5, bounds)
    assert not _inside(5, 0, bounds)


def test_boxes_overlap_only_when_they_share_an_area() -> None:
    from rasterio.coords import BoundingBox

    bounds = BoundingBox(left=0, bottom=0, right=10, top=10)
    assert _boxes_overlap((9, 9, 11, 11), bounds)
    assert _boxes_overlap((-1, -1, 1, 1), bounds)
    beside = [(10, 4, 11, 5), (-1, 4, 0, 5), (4, 10, 5, 11), (4, -1, 5, 0)]
    assert not any(_boxes_overlap(box, bounds) for box in beside)


def test_a_polygon_between_pixel_centres_says_so(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        assert polygon_shares(box(7.1, 7.1, 7.2, 7.2), src).reason == "no_pixel_centre"


def test_the_nodata_value_given_is_the_one_used(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        assert label_polygon(box(6.1, 6.1, 7.9, 7.9), src, nodata=2).reason == "all_nodata"
        assert label_polygon(box(7.1, 7.1, 7.2, 7.2), src, nodata=2).reason == "nodata"


def test_a_large_polygon_is_read_at_a_coarser_scale(tmp_path: Path) -> None:
    import rasterio

    data = np.full((10, 10), 2, dtype=np.uint16)
    data[::2, ::2] = 1  # a quarter of the pixels: a coarser read cannot see the pattern
    with rasterio.open(write_raster(tmp_path / "eunis.tif", data)) as src:
        whole = box(0, 0, 10, 10)
        assert label_polygon(whole, src).shares == (0.25, 0.75)
        assert len(label_polygon(whole, src, max_pixels=25).codes) == 1


def test_label_table_takes_the_lowest_code_of_a_tie_in_any_order() -> None:
    from pampa_assessment.prepare.labelling import Label, label_table

    tie = Label(codes=(40, 20), shares=(0.5, 0.5), method="polygon")
    assert label_table(["way/1"], [tie], "x", {20: "a", 40: "b"})["max_x_share_code"].to_list() == [20]


def test_a_polygon_that_only_touches_the_edge_of_the_raster_gets_a_reason(raster_path: Path) -> None:
    import rasterio

    # Thinner than the window's rounding, on the raster's bottom edge.
    thin = Polygon([(0.0, 0.0), (0.0, 2e-132), (6.0, 0.0)])
    with rasterio.open(raster_path) as src:
        assert label_polygon(thin, src).reason == "centroid_outside_raster"


def test_a_polygon_with_no_height_takes_the_pixel_under_its_centroid(raster_path: Path) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        label = label_polygon(Polygon([(6.0, 5.0), (7.0, 5.0), (7.0, 5.0)]), src)
    assert (label.method, label.codes) == ("centroid", (2,))


_AT = st.floats(-3, 13) | st.sampled_from([0.0, 5.0, 10.0])


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(ring=st.lists(st.tuples(_AT, _AT), min_size=3, max_size=7))
def test_any_ring_gets_shares_that_sum_to_one_or_a_reason(
    raster_path: Path, ring: list[tuple[float, float]]
) -> None:
    import rasterio

    with rasterio.open(raster_path) as src:
        label = label_polygon(Polygon(ring), src)
    assert (label.method is None) == (label.reason is not None)
    assert not label.shares or sum(label.shares) == pytest.approx(1.0)


def test_a_polygon_thinner_than_the_rounding_of_a_pixel_has_no_shares(raster_path: Path) -> None:
    import rasterio

    thin = Polygon([(0.0, 0.0), (0.0, 2e-132), (6.0, 0.0)])
    with rasterio.open(raster_path) as src:
        assert polygon_shares(thin, src).reason == "no_pixel_centre"
