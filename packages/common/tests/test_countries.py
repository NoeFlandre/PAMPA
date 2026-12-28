import json
from dataclasses import replace

import numpy as np
import polars as pl
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st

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
    assert set(continent) <= set(countries.CONTINENTS)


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


def _islands(*boxes: tuple[str, float, float, float, float]) -> countries.Borders:
    """The borders of rectangular countries, each a name and its west, south, east and north."""
    return countries.borders_from(
        [
            {
                "properties": {"ADMIN": name, "CONTINENT": "Oceania"},
                "geometry": shapely.geometry.mapping(shapely.box(*sides)),
            }
            for name, *sides in boxes
        ]
    )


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


def test_names_are_kept_whole_as_python_objects(borders):
    assert borders.country.dtype == object
    assert borders.continent.dtype == object


def test_a_point_with_only_one_coordinate_stays_empty(borders):
    country, continent = countries.locate(np.array([np.nan, 0.5]), np.array([0.5, np.nan]), borders)
    assert country.tolist() == [None, None]
    assert continent.tolist() == [None, None]


def test_the_polygon_decides_and_not_the_box_around_it():
    """The point is in the box of the triangle, far from the triangle itself."""
    triangle = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [0, 10], [0, 0]]]}
    borders = countries.borders_from([{**FEATURES[0], "geometry": triangle}])
    country, _ = countries.locate(np.array([9.0, 1.0]), np.array([9.0, 1.0]), borders)
    assert country.tolist() == [None, "Aland"]


def test_a_point_as_near_to_two_countries_takes_one_of_them():
    squares = [
        {
            **FEATURES[n],
            "geometry": {"type": "Polygon", "coordinates": [[[a, 0], [b, 0], [b, 1], [a, 1], [a, 0]]]},
        }
        for n, (a, b) in enumerate([(-1.0, -0.0625), (0.0625, 1.0)])
    ]
    borders = countries.borders_from(squares)
    country, continent = countries.locate(np.array([0.5, 0.5]), np.array([0.0, 0.5]), borders)
    assert (country[0], continent[0]) in {("Aland", "Europe"), ("Bland", "Africa")}
    assert country[1] == "Bland"


def test_the_columns_are_text_even_when_no_point_has_a_country(borders):
    out = countries.place(pl.DataFrame({"lat": [50.0], "lon": [50.0]}), borders)
    assert out.schema["country"] == pl.String
    assert out.schema["continent"] == pl.String


def test_a_point_just_across_the_antimeridian_takes_the_nearest_country():
    # A country that ends at 180 degrees east, and one that starts at 180 degrees west.
    borders = _islands(("East", 179, 0, 180, 1), ("West", -180, 5, -179, 6))
    lat, lon = np.array([0.5, 5.5, 0.5]), np.array([-179.95, 179.95, -179.85])
    country, _ = countries.locate(lat, lon, borders)
    assert country.tolist() == ["East", "West", None]


def test_a_point_near_a_country_on_its_side_of_the_antimeridian_does_not_look_across():
    borders = _islands(("East", 178, 0, 179.95, 1), ("West", -180, 0, -178, 1))
    assert countries.locate(np.array([0.5]), np.array([179.99]), borders)[0].tolist() == ["East"]


def test_a_country_far_across_the_antimeridian_is_not_taken():
    borders = _islands(("West", -179, 0, -178, 1))
    assert countries.locate(np.array([0.5]), np.array([179.99]), borders)[0].tolist() == [None]


@given(st.lists(st.tuples(*[st.none() | st.floats()] * 2), max_size=6))
def test_any_coordinates_give_one_row_each(points):
    frame = pl.DataFrame(points, schema={"lat": pl.Float64, "lon": pl.Float64}, orient="row")
    out = countries.place(frame, countries.borders_from(FEATURES))
    assert out.height == len(points)
    assert (out["country"].is_null() == out["continent"].is_null()).all()


def test_the_borders_are_read_from_the_pinned_file(tmp_path, monkeypatch):
    square = {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]]}
    file = tmp_path / "borders.geojson"
    properties = {"ADMIN": "Testland", "CONTINENT": "Europe"}
    file.write_text(json.dumps({"features": [{"properties": properties, "geometry": square}]}))
    asked = []
    monkeypatch.setattr(countries.pinned, "fetch", lambda *args: asked.append(args[:2]) or file)
    borders = countries.natural_earth.__wrapped__()  # past its cache
    assert asked == [(countries.URL, countries.SHA256)]
    assert borders.country.tolist() == ["Testland"]


def test_a_point_between_two_countries_takes_one(borders):
    tree = shapely.STRtree(np.array([shapely.box(0, 0, 1, 1), shapely.box(1.2, 0, 2, 1)]))
    both = replace(borders, tree=tree)
    near, nearest = countries._nearest(both, np.array([1.1]), np.array([0.5]))
    assert (len(near), len(nearest)) == (1, 1)


def test_a_point_across_the_antimeridian_takes_one_country(borders):
    boxes = [shapely.box(-179.98, 0, -179, 1), shapely.box(-179.98, 1.02, -179, 2)]
    both = replace(borders, tree=shapely.STRtree(np.array(boxes)))
    near, _ = countries._nearest(both, np.array([179.99]), np.array([1.01]))
    assert near.tolist() == [0]


def test_a_point_in_a_hole_or_beside_a_shape_is_not_inside_it():
    ring = shapely.box(0, 0, 3, 3).difference(shapely.box(1, 1, 2, 2))
    points = shapely.points([0.5, 1.5, 2.5], [0.5, 1.5, 2.5])
    point, polygon = countries.holding(points, shapely.STRtree(np.array([ring])))
    assert (point.tolist(), polygon.tolist()) == ([0, 2], [0, 0])


def test_only_the_points_inside_no_country_look_for_the_nearest(borders, monkeypatch):
    asked = []
    real = countries._nearest
    monkeypatch.setattr(
        countries, "_nearest", lambda held, lon, lat: asked.append(lon.tolist()) or real(held, lon, lat)
    )
    countries.locate(np.array([0.5, 0.5]), np.array([0.5, 1.01]), borders)
    assert asked == [[1.01]]
