import h3
import h3.api.basic_int as h3_int
import numpy as np
import polars as pl
import pytest

from pampa_corpus.publish import geo


def _cell(lat: float, lon: float, resolution: int = 5) -> int:
    return int(h3_int.latlng_to_cell(lat, lon, resolution))


def test_hex_counts_sums_points_per_cell():
    pts = pl.DataFrame({"lat": [48.85, 48.8501, -33.9], "lon": [2.35, 2.3501, 18.4], "n": [2, 3, 7]})
    out = geo.hex_counts(pts).sort("n")
    assert out.rows() == [
        (_cell(48.85, 2.35, geo.CELL_RESOLUTION), 5),
        (_cell(-33.9, 18.4, geo.CELL_RESOLUTION), 7),
    ]
    assert out.schema == {"cell": pl.UInt64, "n": pl.Int64}


def test_hex_counts_come_in_cell_order_so_a_map_draws_its_cells_in_the_same_order_every_run():
    pts = pl.DataFrame(
        {"lat": [-33.9, 48.85, 35.68, 48.85], "lon": [18.4, 2.35, 139.69, 2.35], "n": [1, 2, 3, 4]}
    )
    cells = geo.hex_counts(pts)["cell"].to_list()
    assert cells == sorted(cells)


def test_hex_counts_defaults_to_the_cell_resolution():
    pts = pl.DataFrame({"lat": [48.85], "lon": [2.35], "n": [1]})
    assert geo.hex_counts(pts)["cell"].item() == _cell(48.85, 2.35, geo.CELL_RESOLUTION)


def test_hex_counts_of_no_points():
    pts = pl.DataFrame(
        {"lat": [], "lon": [], "n": []}, schema={"lat": pl.Float64, "lon": pl.Float64, "n": pl.Int64}
    )
    assert geo.hex_counts(pts).height == 0


def test_h3_cells_and_parents():
    lon, lat = np.array([2.35, 18.4]), np.array([48.85, -33.9])
    cells = geo.h3_cells(lon, lat)
    assert cells.dtype == np.uint64
    assert cells.tolist() == [
        h3.str_to_int(h3.latlng_to_cell(a, o, geo.CELL_RESOLUTION)) for a, o in zip(lat, lon, strict=True)
    ]


def test_cell_area_is_the_mean_area_of_the_resolution_to_the_ten_km2():
    assert geo.cell_area_km2() == "250"
    assert geo.cell_area_km2(4) == "1,770"


def test_h3_cells_take_integer_degrees_and_need_as_many_latitudes_as_longitudes():
    assert geo.h3_cells(np.array([2]), np.array([48])).tolist() == [
        h3_int.latlng_to_cell(48.0, 2.0, geo.CELL_RESOLUTION)
    ]
    with pytest.raises(ValueError, match=r"shorter"):
        geo.h3_cells(np.array([2.0]), np.array([48.0, 49.0]))
