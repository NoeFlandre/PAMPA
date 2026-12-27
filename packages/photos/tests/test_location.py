import json
from datetime import UTC, datetime

import numpy as np
import polars as pl
import pytest
import shapely

from pampa_photos.curate import location, shape

NOW = datetime(2026, 12, 8, tzinfo=UTC)
# One square island, 0 to 10 degrees on both axes.
ISLAND = shapely.MultiPolygon([shapely.box(0, 0, 10, 10)])


def _photos(rows) -> pl.DataFrame:
    """Photos from rows (platform, photo_id, lat, lon, captured_at)."""
    return pl.DataFrame(
        rows, schema=["platform", "photo_id", "lat", "lon", "captured_at"], orient="row"
    ).cast({"lat": pl.Float64, "lon": pl.Float64, "captured_at": pl.String})


def _captions(rows) -> pl.DataFrame:
    """Captions from rows (platform, photo_id, caption)."""
    schema = {"platform": pl.String, "photo_id": pl.String, "caption": pl.String}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _captioned(rows) -> pl.DataFrame:
    return location.caption_flags(_captions(rows).lazy()).collect()


def _flags(rows, captions=()) -> dict[str, dict[str, object]]:
    found = location.location_flags(_photos(rows), _captioned(captions), ISLAND, NOW)
    return {row["photo_id"]: row for row in found.iter_rows(named=True)}


def _one(lat, lon, captured_at="2020-05-01T10:00:00Z", platform="flickr"):
    return _flags([(platform, "a", lat, lon, captured_at)])["a"]


@pytest.mark.parametrize(
    ("lat", "lon", "bad"),
    [
        (0.004, -0.003, True),
        (0.0, 5.123456, True),
        (5.123456, 0.0, True),
        (0.004, 5.654321, False),
        (0.01, 0.004, False),
        (0.004, 0.01, False),
        (5.123456, 5.654321, False),
    ],
)
def test_null_island_and_a_zero_coordinate_are_bad_locations(lat, lon, bad):
    assert _one(lat, lon)["bad_location"] is bad


@pytest.mark.parametrize(
    ("lat", "lon", "coarse"),
    [
        (5.12, 5.65, True),  # two decimals on both axes
        (5.123456, 5.65, False),  # only one axis is rounded
        (5.5, 5.25, True),
        (5 + 7 / 60, 5 + 31 / 60, True),  # whole arcminutes on both axes
        (5.0, 5.654321, True),  # a whole degree on one axis
        (5.123456, 5.0, True),
        (5.123456, 5.654321, False),
    ],
)
def test_coarse_locations_have_few_decimals_or_whole_arcminutes_or_a_whole_degree(lat, lon, coarse):
    assert _one(lat, lon)["coarse_location"] is coarse


def test_a_track_that_keeps_its_latitude_and_jumps_in_longitude_is_bad():
    rows = [
        ("mapillary", "a", 5.1001, 5.1, "2025-05-05T04:46:21Z"),
        ("mapillary", "b", 5.1002, 8.4, "2025-05-05T04:46:23Z"),  # 3.3 degrees in 2 s, same latitude
        ("mapillary", "c", 7.3001, 9.7, "2025-05-05T04:46:20Z"),  # another place: both axes differ
    ]
    flags = _flags(rows)
    assert (flags["a"]["bad_location"], flags["b"]["bad_location"]) == (True, True)
    assert flags["c"]["bad_location"] is False


def test_a_latitude_jump_with_the_longitude_kept_is_bad_too():
    rows = [
        ("mapillary", "a", 5.1, 5.3001, "2021-11-26T15:21:52Z"),
        ("mapillary", "b", -5.1, 5.3002, "2021-11-26T15:21:52Z"),
    ]
    assert all(row["bad_location"] for row in _flags(rows).values())


@pytest.mark.parametrize(
    "rows",
    [
        pytest.param(
            [
                ("mapillary", "a", 5.1001, 5.1, "2025-05-05T04:46:21Z"),
                ("mapillary", "b", 5.1002, 8.4, "2025-05-05T04:46:30Z"),  # 9 s later
                ("flickr", "c", 5.1003, 2.4, "2025-05-05T04:46:21Z"),  # same second, other platform
            ],
            id="far-apart-in-time-or-on-another-platform",
        ),
        pytest.param(
            [
                ("inaturalist", "a", 5.1001, 5.1, "2025-05-05"),
                ("inaturalist", "b", 5.1002, 8.4, "2025-05-05"),
            ],
            id="a-date-alone",
        ),
        # Flickr writes the year 0 for a photo without a date: they were not taken in the same second.
        pytest.param(
            [
                ("flickr", "a", 33.8943, 39.6121, "0000-01-01T00:00:00"),
                ("flickr", "b", 33.9486, 39.6121, "0000-01-01T00:00:00"),
            ],
            id="an-impossible-date",
        ),
        pytest.param(
            [
                ("mapillary", "a", 5.1001, 5.1, "2025-05-05T04:46:21Z"),
                ("mapillary", "b", 5.1002, 5.1003, "2025-05-05T04:46:22Z"),
            ],
            id="a-small-shift-along-a-road",
        ),
        pytest.param(
            [
                ("mapillary", "a", 5.1001, 179.9999, "2025-05-05T04:46:21Z"),
                ("mapillary", "b", 5.1002, -179.9999, "2025-05-05T04:46:22Z"),
            ],
            id="across-the-antimeridian",
        ),
    ],
)
def test_photos_that_are_not_a_jump_of_one_track_are_not_bad(rows):
    assert not any(row["bad_location"] for row in _flags(rows).values())


def test_jumps_compares_every_pair_within_the_window_not_only_neighbours():
    seconds = np.array([0, 1, 2, 3])
    lat = np.array([1.0, 3.0, 4.0, 1.0001])  # 0 and 3 share a latitude, 3 s apart
    lon = np.array([1.0, 2.0, 3.0, 2.0])  # 1 and 3 share a longitude, 2 s apart
    assert location.jumps(seconds, lat, lon).tolist() == [True, True, False, True]


def test_stacked_counts_the_photos_of_the_platform_on_exactly_the_same_point():
    rows = [
        ("flickr", f"f{i}", 5.123456, 5.654321, "2020-05-01T10:00:00Z") for i in range(location.STACK_MIN)
    ]
    rows += [("wikimedia", "w", 5.123456, 5.654321, "2020-05-01T10:00:00Z")]
    flags = _flags(rows)
    assert (flags["f0"]["pile"], flags["f0"]["stacked_location"]) == (location.STACK_MIN, True)
    assert (flags["w"]["pile"], flags["w"]["stacked_location"]) == (1, False)


def test_at_sea_is_more_than_20_km_from_the_coast_and_land_is_0_km():
    on_land, near, far = _one(5.123456, 5.654321), _one(5.123456, 10.1), _one(5.123456, 11.0)
    assert (on_land["sea_km"], on_land["at_sea"]) == (0.0, False)
    assert near["sea_km"] == pytest.approx(
        0.1 * location.KM_PER_DEGREE * np.cos(np.radians(5.123456)), rel=1e-3
    )
    assert near["at_sea"] is False
    assert far["at_sea"] is True


def test_sea_distance_shrinks_longitude_degrees_away_from_the_equator():
    north = shapely.MultiPolygon([shapely.box(0, 59, 10, 61)])
    km = location.sea_km(np.array([60.0]), np.array([11.0]), north)
    assert km[0] == pytest.approx(location.KM_PER_DEGREE * np.cos(np.radians(60)), rel=1e-3)


@pytest.mark.parametrize(
    ("caption", "aircraft", "not_photo"),
    [
        ("This is real-world photography taken from an airplane, looking down over fields.", True, False),
        ("A view over the clouds, with the edge of an aircraft wing in the foreground.", True, False),
        ("A small white airplane is parked on the grass beside a hangar.", False, False),
        ("This image depicts a map of a river valley with its roads.", False, True),
        ("The image is an illustration of a castle.", False, True),
        ("This is a real-world photograph of a street with a map board.", False, False),
    ],
)
def test_caption_flags(caption, aircraft, not_photo):
    flags = _flags([("flickr", "a", 5.123456, 5.654321, "2020-05-01T10:00:00Z")], [("flickr", "a", caption)])[
        "a"
    ]
    assert (flags["aircraft_view"], flags["not_photo"]) == (aircraft, not_photo)


def test_a_photo_without_a_caption_has_no_caption_flags():
    flags = _one(5.123456, 5.654321)
    assert (flags["aircraft_view"], flags["not_photo"]) == (None, None)


@pytest.mark.parametrize(
    ("captured_at", "bad"),
    [
        (None, True),
        ("0000-00-00T00:00:00", True),
        ("0000-01-01T00:00:00", True),  # before the first photograph
        ("1825-12-31T00:00:00Z", True),
        ("1826-01-01T00:00:00Z", False),
        ("4501-01-01T00:00:00Z", True),
        ("1970-01-01T00:00:00Z", True),
        ("1989-05-29T06:01:00Z", True),
        ("2019-06-01T12:00:00Z", False),
        ("2019-06-01", False),
        ("2026-12-08T00:00:00Z", False),  # today
        ("2026-12-09T00:00:00Z", True),
    ],
)
def test_bad_timestamps(captured_at, bad):
    assert _one(5.123456, 5.654321, captured_at)["bad_timestamp"] is bad


def test_date_only_timestamps_are_read_next_to_full_ones():
    rows = [
        ("mapillary", "a", 5.1, 5.2, "2021-01-24T14:54:43Z"),
        ("inaturalist", "b", 6.1, 6.2, "2020-10-10"),
        ("inaturalist", "c", 7.1, 7.2, "2000-01-01"),
    ]
    assert {key: row["bad_timestamp"] for key, row in _flags(rows).items()} == {
        "a": False,
        "b": False,
        "c": True,
    }


def test_location_flags_follow_the_columns_of_the_flags_table():
    found = location.location_flags(
        _photos([("flickr", "a", 5.1, 5.2, None)]),
        _captioned([]),
        ISLAND,
        NOW,
    )
    assert found.schema == pl.Schema({"platform": pl.String, "photo_id": pl.String, **location.COLUMNS})
    assert set(location.COLUMNS) <= set(shape.FLAGS_SCHEMA)


def test_with_found_replaces_the_location_columns_and_leaves_null_for_photos_not_found():
    measured = pl.DataFrame(
        [
            ("flickr", "a", "data/flickr/shard-00000.parquet", 10, 5, None),
            ("flickr", "b", "data/flickr/shard-00000.parquet", 10, 5, None),
        ],
        schema=["platform", "photo_id", "shard", "width", "height", "edge_score"],
        orient="row",
    )
    found = location.location_flags(
        _photos([("flickr", "a", 0.0, 0.0, "2020-05-01T10:00:00Z")]),
        _captioned([]),
        ISLAND,
        NOW,
    )
    once = shape.with_found(shape.unset(measured), found)
    twice = shape.with_found(once, found)
    assert twice.equals(once)
    assert once.schema == shape.FLAGS_SCHEMA
    assert once.filter(pl.col("photo_id") == "a")["bad_location"].to_list() == [True]
    assert once.filter(pl.col("photo_id") == "b")["bad_location"].to_list() == [None]


def test_stored_photos_and_caption_flags_read_local_copies(tmp_path):
    (tmp_path / "index").mkdir()
    pl.DataFrame(
        {
            "platform": ["flickr", "flickr"],
            "photo_id": ["a", "b"],
            "lat": [1.0, 2.0],
            "lon": [1.0, 2.0],
            "captured_at": ["x", "y"],
            "status": ["ok", "http_404"],
            "url": ["u", "v"],
        }
    ).write_parquet(tmp_path / "index" / "part-00000.parquet")
    folder = tmp_path / "captions" / "flickr"
    folder.mkdir(parents=True)
    pl.DataFrame(
        {
            "platform": ["flickr"] * 2,
            "photo_id": ["a", "a"],
            "caption": ["This image is a map."] * 2,
            "model": ["m", "m"],
        }
    ).write_parquet(folder / "shard-00000.parquet")
    assert location.stored_photos(tmp_path / "index").to_dicts() == [
        {"platform": "flickr", "photo_id": "a", "lat": 1.0, "lon": 1.0, "captured_at": "x"}
    ]
    assert location.read_caption_flags(tmp_path / "captions").to_dicts() == [
        {"platform": "flickr", "photo_id": "a", "aircraft_view": False, "not_photo": True}
    ]


def test_load_land_reads_every_polygon_of_geojson_files(tmp_path):
    path = tmp_path / "land.geojson"
    features = [
        {"type": "Feature", "geometry": shapely.geometry.mapping(g)}
        for g in (shapely.box(0, 0, 1, 1), shapely.box(2, 2, 3, 3))
    ]
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    assert len(shapely.get_parts(location.load_land([path]))) == 2


def test_jumps_are_judged_strictly_beyond_each_limit():
    five_seconds = np.array([0, location.JUMP_SECONDS])
    same, jump = location.SAME_DEGREES, location.JUMP_DEGREES
    near, far = np.array([0.0, 0.0]), np.array([0.0, 1.0])
    assert location.jumps(five_seconds, near, far).all()
    assert not location.jumps(five_seconds + np.array([0, 1]), near, far).any()
    for kept, moved in (([0.0, same], far), (near, [0.0, jump])):
        assert not location.jumps(five_seconds, np.array(kept), np.array(moved)).any()
        assert not location.jumps(five_seconds, np.array(moved), np.array(kept)).any()


def test_a_track_is_read_in_the_order_of_its_times_not_of_its_rows():
    rows = [
        ("mapillary", "a", 5.1001, 5.1, "2025-05-05T04:46:21Z"),
        ("mapillary", "z", 5.1001, 9.4, "2025-05-05T08:00:00Z"),  # hours later
        ("mapillary", "b", 5.1002, 8.4, "2025-05-05T04:46:23Z"),
    ]
    assert {key: row["bad_location"] for key, row in _flags(rows).items()} == {
        "a": True,
        "z": False,
        "b": True,
    }


def test_a_pile_is_one_point_to_the_sixth_decimal():
    time = "2020-05-01T10:00:00Z"
    rows = [
        ("flickr", "a", 5.1234561, 5.6543211, time),
        ("flickr", "b", 5.1234564, 5.6543214, time),
        ("flickr", "same-lat", 5.1234561, 7.654321, time),
        ("flickr", "same-lon", 7.123456, 5.6543211, time),
    ]
    assert {key: row["pile"] for key, row in _flags(rows).items()} == {
        "a": 2,
        "b": 2,
        "same-lat": 1,
        "same-lon": 1,
    }


def test_sea_distance_goes_to_the_nearest_land_on_both_axes():
    islands = shapely.MultiPolygon([shapely.box(0, 0, 10, 10), shapely.box(14, 0, 20, 10)])
    # Off a corner, then as near to both islands, then on land.
    km = location.sea_km(np.array([12.0, 5.0, 5.0]), np.array([9.5, 12.0, 5.0]), islands)
    assert km[0] == pytest.approx(2 * location.KM_PER_DEGREE)
    assert km[1] == pytest.approx(2 * location.KM_PER_DEGREE * np.cos(np.radians(5.0)))
    assert km[2] == 0.0
    corner = location.sea_km(np.array([12.0]), np.array([21.0]), islands)
    assert corner[0] == pytest.approx(location.KM_PER_DEGREE * np.hypot(2, np.cos(np.radians(12.0))))


def test_sea_distance_is_zero_where_two_land_polygons_overlap():
    land = shapely.MultiPolygon([shapely.box(0, 0, 10, 10), shapely.box(8, 0, 20, 10)])
    km = location.sea_km(np.array([5.0, np.nan]), np.array([9.0, 9.0]), land)
    assert km[0] == 0.0
    assert np.isnan(km[1])


def test_a_photo_captioned_twice_has_one_row_of_flags(tmp_path):
    captions = [("flickr", "a", "This image is a map."), ("flickr", "a", "A street in the rain.")]
    _captions(captions).write_parquet(tmp_path / "shard.parquet")
    assert location.read_caption_flags(tmp_path).height == 1


def test_a_photo_without_coordinates_has_no_location_flags():
    flags = _flags([("flickr", "a", None, None, None), ("flickr", "b", 5.123456, 10.1, None)])
    assert [flags["a"][name] for name in ("sea_km", "at_sea", "bad_location")] == [None, None, None]
    assert flags["b"]["sea_km"] is not None


def test_the_nearest_coast_can_be_across_the_antimeridian():
    east = shapely.MultiPolygon([shapely.box(178, -1, 180, 1), shapely.box(-150, -1, -140, 1)])
    west = shapely.MultiPolygon([shapely.box(-180, -1, -178, 1)])
    tenth = 0.1 * location.KM_PER_DEGREE
    assert location.sea_km(np.array([0.0]), np.array([-179.9]), east)[0] == pytest.approx(tenth, rel=1e-6)
    assert location.sea_km(np.array([0.0]), np.array([179.9]), west)[0] == pytest.approx(tenth, rel=1e-6)


def test_the_other_side_of_the_antimeridian_is_nearer_away_from_the_equator():
    """At 60 degrees north a degree of longitude is half as long. The land on this side is just farther."""
    land = shapely.MultiPolygon([shapely.box(-180, 59, -178, 61), shapely.box(170, 59, 172.9, 61)])
    km = location.sea_km(np.array([60.0]), np.array([176.5]), land)[0]
    assert km == pytest.approx(3.5 * location.KM_PER_DEGREE / 2, rel=1e-3)


def test_the_flags_are_made_from_one_download_of_the_index_and_the_captions(tmp_path, monkeypatch):
    asked = []
    now = datetime(2026, 1, 1, tzinfo=UTC)
    monkeypatch.setattr(location.hub, "head", lambda: "refs/pr/4")
    monkeypatch.setattr(location.hub, "download_folders", lambda *args: asked.append(args) or tmp_path)
    for name in ("stored_photos", "read_caption_flags", "load_land"):
        monkeypatch.setattr(location, name, lambda given, name=name: (name, given))
    monkeypatch.setattr(location, "download_land", lambda folder: folder)
    monkeypatch.setattr(location, "location_flags", lambda *args: args)
    captions = f"captions/{location.CAPTIONER}"
    assert location.compute(tmp_path, now) == (
        ("stored_photos", tmp_path / "index"),
        ("read_caption_flags", tmp_path / captions),
        ("load_land", tmp_path / "land"),
        now,
    )
    assert asked == [(["index", captions], tmp_path / "location-hub", "refs/pr/4")]


def test_timestamps_written_in_two_ways_are_one_track():
    seconds = pl.DataFrame(
        {
            "t": [
                "2025-05-05T04:46:21Z",
                "2025-05-05 04:46:21",
                "2025-05-05T04:46:21.250Z",
                "2025-05-05T04:46:21",
                "2025-05-05T04:46:21+02:00",  # not UTC: left unread
                "2025-05-05",
                "2025-13-05T04:46:21Z",
                "no date at all",
                None,
            ]
        }
    ).select(location.seconds(pl.col("t")))["t"]
    assert seconds.to_list() == [1746420381] * 4 + [None] * 5
