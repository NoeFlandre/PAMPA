import hashlib
import json
import math
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import shapely
from hypothesis import example, given
from hypothesis import strategies as st
from typer.testing import CliRunner

from pampa_corpus import cli, rebuild
from pampa_corpus.build import assemble


def _box_area(west: float, south: float, east: float, north: float) -> float:
    """The area of a box of meridians and parallels on the authalic sphere."""
    r = rebuild.RADIUS
    return r * r * math.radians(east - west) * (math.sin(math.radians(north)) - math.sin(math.radians(south)))


# --- polygons -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("lon", "lat"), [(0, 0), (12.47, 41.9), (-70.6, -33.4), (25.0, 69.9), (179.9, 1.0)])
def test_a_small_box_has_its_spherical_area_and_its_centre(lon, lat):
    box = shapely.box(lon, lat, lon + 0.01, lat + 0.01)
    centre_lat, centre_lon, area = rebuild.place(box)
    assert area == pytest.approx(_box_area(lon, lat, lon + 0.01, lat + 0.01), rel=1e-5)
    assert (centre_lat, centre_lon) == pytest.approx((lat + 0.005, lon + 0.005), abs=1e-5)


def test_a_large_box_keeps_its_equal_area():
    centre_lat, _, area = rebuild.place(shapely.box(10, 40, 12, 42))
    assert area == pytest.approx(
        _box_area(10, 40, 12, 42), rel=2e-3
    )  # straight edges on the plane, not parallels
    assert 40.9 < centre_lat < 41.1


def test_the_projection_goes_back_to_where_it_came_from():
    lon, lat = np.array([12.0, 12.4, 11.7]), np.array([41.0, 41.3, 40.8])
    x, y = rebuild._laea(lon, lat, 12.1, 41.1)
    back = [rebuild._inverse(float(a), float(b), 12.1, 41.1) for a, b in zip(x, y, strict=True)]
    flat = [value for point in back for value in point]
    assert flat == pytest.approx(np.column_stack([lon, lat]).ravel(), abs=1e-9)
    assert rebuild._inverse(0.0, 0.0, 12.1, 41.1) == (12.1, 41.1)


def _row_id(source: str, doc_key: str, position: int) -> str:
    """The build's row id (``build.assemble.row_id``) of one row."""
    return hashlib.blake2b("\x1f".join([source, doc_key, str(position)]).encode(), digest_size=16).hexdigest()


EXTRACTED = pl.DataFrame(
    {
        "osm_type": ["way", "relation"],
        "osm_id": [7, 9],
        "name": ["Park", None],
        "tags": [
            '{"leisure":"park","website":"https://park.org","contact:website":"https://city.org/park"}',
            '{"landuse":"forest","contact:website":"https://forest.org","name:en":"x"}',
        ],
        "geometry": [
            shapely.to_wkb(shapely.box(0, 0, 0.01, 0.01)),
            shapely.to_wkb(shapely.box(1, 1, 1.02, 1.01)),
        ],
    },
    schema_overrides={"osm_type": pl.Enum(["way", "relation"])},
)


def test_polygons_take_their_id_tag_and_place_from_the_extract():
    staged = rebuild.polygons(EXTRACTED)
    assert staged.columns == rebuild.POLYGON_COLUMNS
    assert staged.select("polygon_id", "name", "osm_tag").rows() == [
        ("way/7", "Park", "leisure=park"),
        ("relation/9", None, "landuse=forest"),
    ]
    assert staged["lat"].to_list() == pytest.approx([0.005, 1.005], abs=1e-5)
    assert staged["lon"].to_list() == pytest.approx([0.005, 1.01], abs=1e-5)
    assert staged["area_m2"][1] == pytest.approx(2 * staged["area_m2"][0], rel=1e-3)
    assert staged["geometry"].to_list() == EXTRACTED["geometry"].to_list()


def test_a_place_is_taken_on_a_plane_centred_on_the_polygons_box():
    # A large triangle, far from the equator: where the plane is centred moves the centroid (pinned values).
    lat, lon, _ = rebuild.place(shapely.Polygon([(0, 40), (30, 40), (0, 70)]))
    assert (lat, lon) == pytest.approx((50.96217669802399, 12.288914839776456), abs=1e-9)


# Fiji-sized islands on both sides of the antimeridian: OpenStreetMap splits such a polygon at ±180°.
EAST_PART, WEST_PART = shapely.box(176.0, -19, 180.0, -15), shapely.box(-180.0, -19, -178, -15)


@pytest.mark.parametrize("shift", [10, 30])
def test_a_polygon_across_the_antimeridian_has_the_place_of_the_same_shape_away_from_it(shift):
    lat, lon, area = rebuild.place(shapely.MultiPolygon([EAST_PART, WEST_PART]))
    away = shapely.MultiPolygon(
        [
            shapely.box(176.0 - shift, -19, 180.0 - shift, -15),
            shapely.box(180.0 - shift, -19, 182 - shift, -15),
        ]
    )
    away_lat, away_lon, away_area = rebuild.place(away)
    assert (lat, lon - shift) == pytest.approx((away_lat, away_lon), abs=1e-6)
    assert area == pytest.approx(away_area, rel=1e-9)


def test_a_centroid_past_the_antimeridian_comes_back_within_180_degrees():
    # Most of the area is west of the antimeridian: the centroid lies there, at a negative longitude.
    lat, lon, _ = rebuild.place(
        shapely.MultiPolygon([shapely.box(179.0, -1, 180.0, 0), shapely.box(-180.0, -1, -170, 0)])
    )
    assert lat == pytest.approx(-0.5, abs=0.01)
    assert -180 <= lon < -174


def test_a_polygon_wider_than_half_the_globe_without_crossing_keeps_its_longitudes():
    # A box from -100° to 100°: its bounds span more than 180°, but it does not cross the antimeridian.
    _, lon, _ = rebuild.place(shapely.box(-100.0, 10, 100.0, 11))
    assert lon == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize(
    "parts",
    [
        [(-100, -90), (0, 90)],  # wider once its western part is moved
        [(-100, -80), (80, 100)],  # just as wide once moved
        [(-10, 0), (175, 181)],  # narrower once moved, but its western part reaches 0°
        [(-10, 0.5), (174, 180)],
    ],
)
def test_parts_are_moved_only_from_the_west_and_only_to_narrow_the_polygon(parts):
    polygon = shapely.MultiPolygon([shapely.box(west, 0, east, 1) for west, east in parts])
    assert rebuild._unwrapped(polygon).equals(polygon)


def test_a_polygon_that_crosses_itself_has_the_area_of_its_parts():
    bow_tie = shapely.Polygon([(0, 0), (0.02, 0.02), (0.02, 0), (0, 0.02)])
    lat, lon, area = rebuild.place(bow_tie)
    assert (lat, lon) == pytest.approx((0.01, 0.01), abs=1e-6)
    assert area == pytest.approx(_box_area(0, 0, 0.02, 0.02) / 2, rel=1e-4)


def test_the_cap_around_a_pole_has_its_area():
    # Its corners alone would draw a line: the sides of a ring this wide are followed degree by degree.
    lat, _, area = rebuild.place(shapely.box(-180, 80, 180, 90))
    assert area == pytest.approx(_box_area(-180, 80, 180, 90), rel=1e-3)
    assert 80 <= lat <= 90


@pytest.mark.parametrize(
    "geometry", [shapely.Polygon(), shapely.MultiPolygon(), shapely.Polygon([(0, 0), (1, 1), (2, 2)])]
)
def test_a_polygon_without_an_area_has_no_place(geometry):
    with pytest.raises(ValueError, match="no area"):
        rebuild.place(geometry)


def _osm_degrees(limit: float) -> st.SearchStrategy[float]:
    """Degrees between plus and minus ``limit`` as OpenStreetMap stores them, with 7 decimals."""
    return st.integers(-round(limit * 10**7), round(limit * 10**7)).map(lambda n: n / 10**7)


@given(
    st.tuples(_osm_degrees(179.9), _osm_degrees(89)),
    st.lists(st.tuples(_osm_degrees(0.01), _osm_degrees(0.01)), min_size=3, max_size=8),
)
@example(
    (0.0, 0.0), [(0.0, 0.0078125), (0.0078125, 0.0), (0.0078125, 1.4e-161)]
)  # valid, too thin to measure
def test_any_small_ring_has_a_place_in_its_box_or_no_area(centre, offsets):
    ring = shapely.Polygon([(centre[0] + dx, centre[1] + dy) for dx, dy in offsets])
    try:
        lat, lon, area = rebuild.place(ring)
    except ValueError:
        assert shapely.make_valid(ring).area < 1e-12
        return
    west, south, east, north = ring.bounds
    assert south - 1e-5 <= lat <= north + 1e-5
    assert west - 1e-5 <= lon <= east + 1e-5
    assert area > 0


def test_no_polygon_stages_to_an_empty_table():
    assert rebuild.polygons(EXTRACTED.head(0)).height == 0


# --- links --------------------------------------------------------------------------------------------------


def test_website_links_are_the_tags_values_as_they_are():
    assert rebuild.website_links(EXTRACTED).rows() == [
        ("https://city.org/park", "way/7"),
        ("https://forest.org", "relation/9"),
        ("https://park.org", "way/7"),
    ]


def test_wiki_links_take_osm_ids_back_from_area_ids():
    links = pl.DataFrame({"document_id": ["d1", "d1", "d2", "d2"], "osm_id": [74, 74, 31, 74283118]})
    assert rebuild.wiki_links(links).rows() == [
        ("d1", "way/37"),
        ("d2", "relation/15"),
        ("d2", "way/37141559"),
    ]


def test_description_links_are_the_tags_polygon():
    tags = pl.DataFrame(
        {"description_identity": ["a", "a", "b"], "osm_type": ["way", "way", "relation"], "osm_id": [1, 1, 2]}
    )
    assert rebuild.description_links(tags).rows() == [("a", "way/1"), ("b", "relation/2")]


# --- each row's text again ----------------------------------------------------------------------------------


def test_permalinks_map_a_revision_url_to_its_document():
    documents = pl.DataFrame(
        {
            "document_id": ["Q1:wikipedia:it:Roma:42"],
            "language": ["it"],
            "project": ["wikipedia"],
            "revision_id": [42],
        }
    )
    assert rebuild.permalinks(documents).rows() == [
        ("https://it.wikipedia.org/w/index.php?oldid=42", "Q1:wikipedia:it:Roma:42")
    ]


def test_description_ids_are_one_per_sentence_or_one_for_an_unsplit_value():
    descriptions = pl.DataFrame(
        {"description_identity": ["a", "b", "c"], "sentences": [["One.", "Two."], [], None]},
        schema={"description_identity": pl.String, "sentences": pl.List(pl.String)},
    )
    ids = rebuild.description_ids(descriptions).sort("doc_key", "id")
    assert ids.height == 4
    assert set(ids["id"]) == {
        _row_id("osm_description", "a", 0),
        _row_id("osm_description", "a", 1),
        _row_id("osm_description", "b", 0),
        _row_id("osm_description", "c", 0),
    }
    assert ids["doc_key"].to_list() == ["a", "a", "b", "c"]


def test_no_description_gives_typed_empty_ids():
    descriptions = pl.DataFrame(schema={"description_identity": pl.String, "sentences": pl.List(pl.String)})
    assert rebuild.description_ids(descriptions).schema == pl.Schema({"id": pl.String, "doc_key": pl.String})


ROWS = pl.DataFrame(
    {
        "id": ["w1", "p1", "v1", "d1", "d2"],
        "source": ["website", "wikipedia", "wikivoyage", "osm_description", "osm_description"],
        "url": [
            "https://a.org",
            "https://it.wikipedia.org/w/index.php?oldid=42",
            "https://v",
            "https://osm/w1",
            "https://osm/w2",
        ],
    }
)


def test_doc_keys_find_each_rows_text():
    wiki = pl.DataFrame(
        {"url": ["https://it.wikipedia.org/w/index.php?oldid=42"], "doc_key": ["Q1:wikipedia:it:Roma:42"]}
    )
    descriptions = pl.DataFrame({"id": ["d1"], "doc_key": ["a"]})
    keyed = rebuild.doc_keys(ROWS, wiki, descriptions).sort("id")
    assert keyed.select("id", "doc_key").rows() == [
        ("d1", "a"),
        ("d2", None),
        ("p1", "Q1:wikipedia:it:Roma:42"),
        ("v1", None),
        ("w1", "https://a.org"),
    ]


def test_unknown_sources_are_listed():
    assert rebuild.unknown_sources(ROWS) == []
    assert rebuild.unknown_sources(pl.DataFrame({"source": ["website", "geograph"]})) == ["geograph"]


# --- places of each row -------------------------------------------------------------------------------------


def test_reattach_takes_each_place_from_the_polygons_of_the_text_or_else_of_the_row():
    places = [c for c in assemble.META_COLUMNS if c != "polygon_ids"]
    rows = pl.DataFrame(
        {
            "id": ["r1", "r2", "r3"],
            "text": ["A", "B", "C"],
            "polygon_ids": [["way/9"], ["way/2", "way/3"], ["way/9"]],
            **{c: ["old"] * 3 for c in places},
            "doc_key": ["k1", None, "k1"],
        }
    )
    docs = pl.DataFrame({"doc_key": ["k1"], "polygon_ids": [["way/1"]], **{c: ["new"] for c in places}})
    shapes = pl.DataFrame({"polygon_id": ["way/3", "way/2"], **{c: ["third", "second"] for c in places}})
    every, carried = rebuild.reattach(rows, docs, shapes)
    assert every.columns == ["id", "text", *assemble.META_COLUMNS]
    kept = ("r2", "B", ["way/2", "way/3"], *["second"] * len(places))
    assert every.rows() == [
        ("r1", "A", ["way/1"], *["new"] * len(places)),
        kept,
        ("r3", "C", ["way/1"], *["new"] * len(places)),
    ]
    assert carried.rows() == [kept]


def test_measured_replaces_the_centre_and_area_by_those_of_the_geometry():
    box = shapely.box(12.0, 41.0, 12.01, 41.01)
    old = pl.DataFrame({"lat": [0.0], "area_m2": [1.0], "geometry": [box.wkb], "lon": [0.0]})
    assert rebuild.measured(old).select("lat", "lon", "area_m2").row(0) == rebuild.place(box)
    assert rebuild.measured(old).columns == old.columns


def test_carried_rows_bring_their_release_polygons_the_extracts_lack():
    kept = pl.DataFrame({"polygon_id": ["way/1"], "region": ["x"]})
    release = pl.DataFrame({"region": ["x", "y", "z"], "polygon_id": ["way/1", "relation/2", "way/3"]})
    carried = pl.DataFrame({"polygon_ids": [["way/1", "relation/2"], ["relation/2"]]})
    assert rebuild.carried_polygons(carried, kept, release).rows() == [("relation/2", "y")]


# --- staging an extract, and the polygons and documents of all of them --------------------------------------


def test_stage_gives_every_sources_polygons_and_the_website_links():
    extracted = {source: EXTRACTED.head(0) for source in rebuild.extract.Source}
    extracted[rebuild.extract.Source.WEBSITE] = EXTRACTED
    extracted[rebuild.extract.Source.WIKI] = EXTRACTED.head(1)
    candidates, links = rebuild.stage(extracted, "x-latest")
    assert candidates.select("polygon_id", "source", "stem").rows() == [
        ("way/7", "website", "x-latest"),
        ("relation/9", "website", "x-latest"),
        ("way/7", "wiki", "x-latest"),
    ]
    assert links.height == 3


def test_places_keep_one_row_per_polygon_from_the_smallest_extract():
    small = rebuild.polygons(EXTRACTED.head(1)).with_columns(
        source=pl.lit("wiki"), stem=pl.lit("centro-latest")
    )
    big = rebuild.polygons(EXTRACTED).with_columns(source=pl.lit("website"), stem=pl.lit("italy-latest"))
    links = pl.DataFrame({"doc_key": ["https://park.org", "Q1:doc"], "polygon_id": ["way/7", "relation/9"]})
    kept, docs = rebuild.places(pl.concat([small, big]).lazy(), links.lazy())
    assert kept.select("polygon_id", "region").sort("polygon_id").rows() == [
        ("relation/9", "italy"),
        ("way/7", "centro"),
    ]
    assert kept.columns == assemble.POLYGON_COLUMNS
    assert set(kept["country"]) == {"Testland"}  # from the coordinates
    assert docs.sort("doc_key").select("doc_key", "polygon_ids", "region").rows() == [
        ("Q1:doc", ["relation/9"], "italy"),
        ("https://park.org", ["way/7"], "centro"),
    ]


def test_the_extract_with_fewer_polygons_wins_whatever_its_name_and_polygons_sort_by_region_then_id():
    small = rebuild.polygons(EXTRACTED.tail(1)).with_columns(
        source=pl.lit("wiki"), stem=pl.lit("zambia-latest")
    )
    big = rebuild.polygons(pl.concat([EXTRACTED, EXTRACTED.with_columns(osm_id=pl.lit(3, pl.Int64))]))
    big = big.with_columns(source=pl.lit("website"), stem=pl.lit("albania-latest"))
    kept, _ = rebuild.places(
        pl.concat([small, big]).lazy(), pl.LazyFrame(schema=dict.fromkeys(rebuild.LINK_COLUMNS, pl.String))
    )
    assert kept.select("region", "polygon_id").rows() == [
        ("albania", "relation/3"),
        ("albania", "way/3"),
        ("albania", "way/7"),
        ("zambia", "relation/9"),
    ]


# --- what changed against the release -----------------------------------------------------------------------

BEFORE = pl.DataFrame(
    {
        "id": ["a", "b", "c"],
        "source": ["website", "wikipedia", "wikipedia"],
        "text": ["A", "B", "C"],
        "polygon_ids": [["way/1"], ["way/74"], ["way/74"]],
        "region": ["albania", "albania", "albania"],
        "lat": [1.0, 2.0, 2.0],
        "lon": [1.0, 2.0, 2.0],
    }
)
AFTER = BEFORE.with_columns(
    polygon_ids=pl.Series([["way/1"], ["way/37"], ["way/37"]]),
    region=pl.Series(["albania", "albania", "greece"]),
    lat=pl.Series([1.5, 2.0, 2.0]),
)


def test_unchanged_compares_every_column_but_the_places():
    assert rebuild.unchanged(BEFORE, AFTER.reverse())
    assert not rebuild.unchanged(BEFORE, AFTER.with_columns(text=pl.lit("x")))
    assert not rebuild.unchanged(BEFORE, AFTER.head(2))


def test_row_changes_count_per_source():
    changes = rebuild.row_changes(BEFORE, AFTER)
    assert changes.rows() == [("website", 1, 0, 0, 0.5, 0.5), ("wikipedia", 2, 2, 1, None, None)]


def test_polygon_changes_explain_the_area_ids():
    before = pl.Series(["way/1", "way/74", "relation/31"])
    after = pl.Series(["way/1", "way/37", "relation/15", "way/5"])
    assert rebuild.polygon_changes(before, after) == {
        "before": 3,
        "after": 4,
        "gone": 2,
        "gone_were_area_ids": 2,
        "added": 3,
        "added_were_area_ids": 2,
    }
    assert rebuild.polygon_changes(after.head(1), after.head(1))["gone"] == 0
    assert rebuild.polygon_changes(pl.Series(["way/1"]), pl.Series(["way/2"]))["gone_were_area_ids"] == 0


def test_a_move_in_longitude_alone_counts():
    moved = rebuild.row_changes(BEFORE, BEFORE.with_columns(lon=pl.Series([1.0, 2.25, 2.0])))
    assert moved.filter(source="wikipedia")["moved_max"].to_list() == [0.25]


def test_summed_adds_counts_and_keeps_the_farthest_moves():
    parts = pl.DataFrame(
        {
            "source": ["wikipedia", "wikipedia", "website"],
            "rows": [2, 3, 1],
            "polygons_changed": [2, 3, 0],
            "region_changed": [1, 0, 0],
            "moved_p99": [None, 0.2, 0.1],
            "moved_max": [None, 0.3, 0.1],
        }
    )
    assert rebuild.summed(parts).rows() == [("website", 1, 0, 0, 0.1, 0.1), ("wikipedia", 5, 5, 1, 0.2, 0.3)]


def test_an_unplaced_problem_names_its_biggest_documents():
    unplaced = pl.DataFrame(
        {
            "url": ["https://c", "https://b", "https://a", "https://a"],
            "region": ["x", "x", "y", "y"],
            "polygon_ids": [["way/3"], ["way/2"], ["way/1"], ["way/1"]],
        }
    )
    assert rebuild.unplaced_problem("data/website/eng_Latn", unplaced) == (
        "data/website/eng_Latn: 4 rows without places, in 3 documents, "
        "e.g. https://a (2 rows, y, ['way/1']); https://b (1 rows, x, ['way/2']); "
        "https://c (1 rows, x, ['way/3'])"
    )


def test_replaced_lists_the_old_shards_not_written_again():
    files = [
        "data/website/en/a.parquet",
        "data/website/en/b.parquet",
        "polygons/shapes/s.parquet",
        "README.md",
    ]
    assert rebuild.replaced(files, {"data/website/en/a.parquet": "p"}) == [
        "data/website/en/b.parquet",
        "polygons/shapes/s.parquet",
    ]


def test_rebuild_report_gathers_changes_and_problems():
    change = pl.DataFrame(
        {"source": ["website"], "rows": [2], "polygons_changed": [0], "region_changed": [0]}
    ).with_columns(moved_p99=pl.lit(0.0), moved_max=pl.lit(0.1))
    done = [(["data/website/en: 1 rows without places"], change), ([], change)]
    carried = pl.DataFrame(
        {
            "source": ["website", "website"],
            "url": ["https://a", "https://a"],
            "polygon_ids": [["way/9"], ["way/9"]],
        }
    )
    report = rebuild.rebuild_report(31, done, pl.Series(["way/1"]), pl.Series(["way/1"]), carried)
    assert report["release"] == rebuild.RELEASE
    assert report["pr"] == 31
    assert report["rows"][0]["rows"] == 4
    assert report["polygons"]["gone"] == 0
    assert report["problems"] == ["data/website/en: 1 rows without places"]
    assert report["carried"] == {"rows": 2, "documents": 1, "polygons": 1, "by_source": {"website": 2}}
    names = [f"source {i:02d}" for i in range(30, 0, -1)]
    many = pl.DataFrame({"source": names, "url": names, "polygon_ids": [["way/9"]] * 30})
    report = rebuild.rebuild_report(31, done, pl.Series(["way/1"]), pl.Series(["way/1"]), many)
    assert list(report["carried"]["by_source"]) == sorted(names)


def test_the_rebuild_command_prints_the_report(monkeypatch):
    calls = []
    monkeypatch.setattr(
        rebuild, "run", lambda pr, work, workers: calls.append((pr, work, workers)) or {"pr": pr}
    )
    result = CliRunner().invoke(cli.app, ["rebuild", "--pr", "31", "--work", "w", "--workers", "4"])
    assert result.exit_code == 0, result.output
    assert calls == [(31, Path("w"), 4)]
    assert json.loads(result.output) == {"pr": 31}


def test_a_permalink_two_documents_share_goes_to_the_one_whose_row_it_is():
    url = "https://en.wikipedia.org/w/index.php?oldid=7"
    wiki = pl.DataFrame({"url": [url, url], "doc_key": ["Q1:doc", "Q2:doc"]})
    mine, first = _row_id("wikipedia", "Q2:doc", 3), _row_id("wikipedia", "Q1:doc", 0)
    rows = pl.DataFrame({"id": [mine, first, "lost"], "source": ["wikipedia"] * 3, "url": [url] * 3})
    keyed = rebuild.doc_keys(
        rows,
        wiki,
        pl.DataFrame({"id": [], "doc_key": []}, schema={"id": pl.String, "doc_key": pl.String}),
    )
    assert keyed.sort("id").select("id", "doc_key").rows() == sorted(
        [("lost", None), (mine, "Q2:doc"), (first, "Q1:doc")]
    )


def test_a_shared_permalink_row_no_document_holds_has_none():
    url = "https://en.wikipedia.org/w/index.php?oldid=7"
    wiki = pl.DataFrame({"url": [url, url], "doc_key": ["Q1:doc", "Q2:doc"]})
    # Two rows share the permalink: positions 0 to 1 + SLACK are tried.
    far = _row_id("wikipedia", "Q2:doc", 2 + rebuild.SLACK)
    near = _row_id("wikipedia", "Q1:doc", 1 + rebuild.SLACK)
    rows = pl.DataFrame(
        {
            "id": [far, near, "w"],
            "source": ["wikipedia", "wikipedia", "website"],
            "url": [url, url, "https://w"],
        }
    )
    empty = pl.DataFrame(schema={"id": pl.String, "doc_key": pl.String})
    keyed = rebuild.doc_keys(rows, wiki, empty)
    assert keyed.columns == [*rows.columns, "doc_key"]
    assert keyed.sort("id").select("id", "doc_key").rows() == sorted(
        [(far, None), (near, "Q1:doc"), ("w", "https://w")]
    )
