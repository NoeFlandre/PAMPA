import numpy as np
import polars as pl
import pytest

from pampa_common import countries

# Two unit squares side by side: A on [0, 1] x [0, 1], B on [2, 3] x [0, 1].
FEATURES = [
    {
        "properties": {"ADMIN": "Aland", "CONTINENT": "Europe"},
        "geometry": {"type": "Polygon", "coordinates": [[[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]]]},
    },
    {
        "properties": {"ADMIN": "Bland", "CONTINENT": "Africa"},
        "geometry": {"type": "Polygon", "coordinates": [[[2, 0], [3, 0], [3, 1], [2, 1], [2, 0]]]},
    },
]


@pytest.fixture
def borders():
    return countries.borders_from(FEATURES)


def test_a_point_inside_takes_its_country_and_continent(borders):
    country, continent = countries.locate(np.array([0.5, 0.5]), np.array([0.5, 2.5]), borders)
    assert country.tolist() == ["Aland", "Bland"]
    assert continent.tolist() == ["Europe", "Africa"]


def test_a_point_just_off_the_coast_takes_the_nearest_country(borders):
    lat = np.array([0.5, 0.5])
    lon = np.array([1.05, 1.95])  # 0.05 degree east of A, 0.05 degree west of B
    country, _ = countries.locate(lat, lon, borders)
    assert country.tolist() == ["Aland", "Bland"]


def test_a_point_farther_than_the_limit_stays_empty(borders):
    lat = np.array([0.5, 5.0])
    lon = np.array([1.0 + 2 * countries.MAX_DEGREES, 0.5])
    country, continent = countries.locate(lat, lon, borders)
    assert country.tolist() == [None, None]
    assert continent.tolist() == [None, None]


def test_place_replaces_country_and_continent_and_keeps_the_rest(borders):
    frame = pl.DataFrame(
        {
            "photo_id": ["1", "2"],
            "lat": [0.5, 40.0],
            "lon": [0.5, 40.0],
            "country": ["Old name", "Somewhere"],
            "continent": ["Old", "Old"],
        }
    )
    out = countries.place(frame, borders)
    assert out.columns == frame.columns
    assert out["photo_id"].to_list() == ["1", "2"]
    assert out["country"].to_list() == ["Aland", None]
    assert out["continent"].to_list() == ["Europe", None]


def test_place_adds_the_columns_when_missing_and_handles_no_rows(borders):
    out = countries.place(pl.DataFrame({"lat": [0.5], "lon": [2.5]}), borders)
    assert out.select("country", "continent").row(0) == ("Bland", "Africa")
    empty = countries.place(pl.DataFrame(schema={"lat": pl.Float64, "lon": pl.Float64}), borders)
    assert empty.height == 0
    assert empty.schema["country"] == pl.String


def test_a_point_without_coordinates_stays_empty(borders):
    frame = pl.DataFrame(
        {"lat": [None, 0.5], "lon": [None, 0.5]}, schema={"lat": pl.Float64, "lon": pl.Float64}
    )
    assert countries.place(frame, borders)["country"].to_list() == [None, "Aland"]


def test_the_boundary_set_is_pinned_by_version_and_hash():
    assert "/v5.1.2/" in countries.URL
    assert countries.URL.endswith("ne_10m_admin_0_countries.geojson")
    assert len(countries.SHA256) == 64
