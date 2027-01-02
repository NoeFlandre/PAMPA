import hashlib
import json
import math
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq
import pytest
import shapely
from hypothesis import example, given
from hypothesis import strategies as st
from pampa_common.failures import CannotRunError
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


def test_a_polygon_smaller_than_a_square_metre_has_a_place():
    lat, lon, area = rebuild.place(shapely.box(2.0, 1.0, 2.000005, 1.000005))
    assert (lat, lon) == pytest.approx((1.0, 2.0), abs=1e-4)
    assert 0.1 < area < 0.5


def test_a_shape_without_an_area_is_named_by_its_start_only():
    line = shapely.Polygon([(i / 1000, i / 1000) for i in range(100)])
    with pytest.raises(ValueError, match="no area") as stop:
        rebuild.place(line)
    assert str(stop.value) == f"no area, so no place: {line.wkt[:200]}"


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
    links = links.with_columns(polygon_id=pl.format("a-latest:way:{}", "osm_id"))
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


def test_many_rows_keep_their_order_when_they_find_their_text():
    count = 5000
    urls = [f"https://{i * 7919 % count}" for i in range(count)]
    wiki = pl.DataFrame({"url": sorted(urls), "doc_key": sorted(urls)})
    ids = [f"{url} row" for url in urls]
    rows = pl.DataFrame({"id": ids, "source": ["wikipedia"] * count, "url": urls})
    descriptions = pl.DataFrame({"id": sorted(ids), "doc_key": sorted(ids)})
    keys = rebuild.Keys.of(wiki, descriptions)
    found = rebuild.doc_keys(rows, keys, descriptions)
    assert found["id"].to_list() == ids
    assert found["doc_key"].to_list() == urls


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


NO_DESCRIPTION = pl.DataFrame(schema={"id": pl.String, "doc_key": pl.String})


def _keyed(rows: pl.DataFrame, wiki: pl.DataFrame, descriptions: pl.DataFrame) -> pl.DataFrame:
    """``rows`` with their ``doc_key``, from the permalinks and the descriptions' ids."""
    keys = rebuild.Keys.of(wiki, descriptions)
    return rebuild.doc_keys(rows, keys, keys.owned(rows.lazy()))


def test_doc_keys_find_each_rows_text():
    wiki = pl.DataFrame(
        {"url": ["https://it.wikipedia.org/w/index.php?oldid=42"], "doc_key": ["Q1:wikipedia:it:Roma:42"]}
    )
    descriptions = pl.DataFrame({"id": ["d1"], "doc_key": ["a"]})
    keyed = _keyed(ROWS, wiki, descriptions)
    assert keyed.columns == [*ROWS.columns, "doc_key"]
    assert keyed.select("id", "doc_key").rows() == [  # in the order of the rows
        ("w1", "https://a.org"),
        ("p1", "Q1:wikipedia:it:Roma:42"),
        ("v1", None),
        ("d1", "a"),
        ("d2", None),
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
    box = shapely.box(1.995, 0.995, 2.005, 1.005)
    kept = pl.DataFrame({"polygon_id": ["way/1"], "region": ["x"]})
    release = pl.LazyFrame(
        {
            "region": ["x", "y", "z"],
            "lat": [1.0] * 3,
            "lon": [2.0] * 3,
            "area_m2": [3.0] * 3,
            "polygon_id": ["way/1", "relation/2", "way/3"],
            "geometry": [box.wkb] * 3,
        }
    )
    carried = pl.DataFrame({"polygon_ids": [["way/1", "relation/2"], ["relation/2"]]})
    extra = rebuild.carried_polygons(carried, kept, release)
    assert extra.select("polygon_id", "region", "country").rows() == [("relation/2", "y", "Testland")]
    assert extra.select("lat", "lon", "area_m2").row(0) == rebuild.place(box)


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
    assert set(kept.columns) == {*assemble.POLYGON_COLUMNS, "source"} - {"geometry"}  # left on disk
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


def test_the_fingerprint_covers_every_column_but_the_places_in_any_order():
    whole = rebuild.fingerprint(BEFORE)
    assert rebuild.fingerprint(AFTER.reverse()) == whole
    assert rebuild.fingerprint(AFTER.select(sorted(AFTER.columns))) == whole
    assert rebuild.fingerprint(AFTER.with_columns(text=pl.lit("x"))) != whole
    assert rebuild.fingerprint(AFTER.head(2)) != whole
    swapped = AFTER.with_columns(text=pl.Series(["B", "A", "C"]))
    assert rebuild.fingerprint(swapped) != whole


def test_the_fingerprints_of_the_parts_add_up_to_the_tables():
    parts = [BEFORE.slice(2, 1), BEFORE.head(2), BEFORE.head(0)]
    assert rebuild.added(map(rebuild.fingerprint, parts)) == rebuild.fingerprint(BEFORE)
    assert rebuild.added([(1, 2**64 - 1), (2, 3)]) == (3, 2)


def test_row_changes_count_per_source():
    changes = rebuild.row_changes(rebuild.row_moves(BEFORE, AFTER))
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
    moved = rebuild.row_changes(
        rebuild.row_moves(BEFORE, BEFORE.with_columns(lon=pl.Series([1.0, 2.25, 2.0])))
    )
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


def test_documents_of_the_same_size_are_named_by_address():
    urls = [f"https://{i}" for i in range(9, -1, -1)]
    unplaced = pl.DataFrame({"url": urls, "region": "x", "polygon_ids": [["way/1"]] * 10})
    told = rebuild.unplaced_problem("data/website/eng_Latn", unplaced)
    assert [part.split(" ")[0] for part in told.partition("e.g. ")[2].split("; ")] == urls[:4:-1]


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
        "texts/osm/wiki_links/w.parquet",
        "texts/website/pages/p.parquet",
        "README.md",
    ]
    assert rebuild.replaced(files, {"data/website/en/a.parquet": "p"}) == [
        "data/website/en/b.parquet",
        "polygons/shapes/s.parquet",
        "texts/osm/wiki_links/w.parquet",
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
    keyed = _keyed(rows, wiki, NO_DESCRIPTION)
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
    keyed = _keyed(rows, wiki, NO_DESCRIPTION)
    assert keyed.columns == [*rows.columns, "doc_key"]
    assert keyed.sort("id").select("id", "doc_key").rows() == sorted(
        [(far, None), (near, "Q1:doc"), ("w", "https://w")]
    )


# --- the whole build, from files to files -------------------------------------------------------------------


def _fake_stage(monkeypatch, tmp_path: Path) -> list[str]:
    """``_stage_extract`` without the Hub or osmium; returns the extracts it asks for."""
    asked: list[str] = []

    def download(_repo, name, _revision, dest):
        asked.append(name)
        dest.mkdir(parents=True, exist_ok=True)
        (dest / name).write_bytes(b"pbf")
        return dest / name

    monkeypatch.setattr(rebuild.hub, "download", download)
    monkeypatch.setattr(rebuild.geofabrik, "check", lambda paths, index: None)
    kept = dict.fromkeys(rebuild.extract.Source, EXTRACTED)
    monkeypatch.setattr(rebuild.extract, "extract_all", lambda pbf: kept)
    return asked


def test_an_extract_already_staged_is_not_staged_again(tmp_path, monkeypatch):
    asked = _fake_stage(monkeypatch, tmp_path)
    for _ in range(2):
        rebuild._stage_extract("x-latest", tmp_path, tmp_path / "extracts.csv")
    assert asked == ["x-latest.osm.pbf"]
    assert pl.read_parquet(tmp_path / "stage" / "x-latest.parquet").height == 6
    assert pl.read_parquet(tmp_path / "links" / "x-latest.parquet").height == 3
    assert not list(tmp_path.rglob("*.pbf"))


@pytest.mark.parametrize("killed_at", [1, 2, 3])
def test_a_run_killed_while_writing_stages_the_extract_again(tmp_path, monkeypatch, killed_at):
    asked = _fake_stage(monkeypatch, tmp_path)
    write, written = pl.DataFrame.write_parquet, []

    def killed(frame, path, **options):
        written.append(path)
        if len(written) == killed_at:
            path.write_bytes(b"half a file")
            raise KeyboardInterrupt
        write(frame, path, **options)

    monkeypatch.setattr(pl.DataFrame, "write_parquet", killed)
    with pytest.raises(KeyboardInterrupt):
        rebuild._stage_extract("x-latest", tmp_path, tmp_path / "extracts.csv")
    rebuild._stage_extract("x-latest", tmp_path, tmp_path / "extracts.csv")
    assert len(asked) == 2
    assert pl.read_parquet(tmp_path / "links" / "x-latest.parquet").height == 3


SHARED = "https://en.wikipedia.org/w/index.php?oldid=7"
ALONE = "https://en.wikipedia.org/w/index.php?oldid=8"


def _places(name: str, at: float) -> pl.DataFrame:
    """One row of ``META_COLUMNS``."""
    return pl.DataFrame(
        {
            "polygon_ids": [[f"way/{name}"]],
            **{c: [name] for c in ("region", "country", "continent")},
            "lat": [at],
            "lon": [at],
            "name": [name],
            "osm_tag": [name],
            "area_m2": [at],
        }
    )


FACTS = pl.DataFrame(
    {
        "wikidata": ["Q1"],
        "property_id": ["P31"],
        "property_label_en": ["instance of"],
        "value_type": ["wikibase-item"],
        "value_entity_id": ["Q489357"],
        "value_label_en": ["farmhouse"],
        "value_text": ["farmhouse"],
        "numeric_value": pl.Series([None], dtype=pl.Float64),
        "unit_entity_id": [""],
        "rank": ["normal"],
        "value_labels": ["{}"],
    }
)


def _release_rows(rows: list[tuple[str, str, str]]) -> pl.DataFrame:
    """Release rows from (id, source, url), at places the build must replace."""
    ids, sources, urls = zip(*rows, strict=True)
    texts = pl.DataFrame({"id": ids, "source": sources, "url": urls, "text": [f"text of {i}" for i in ids]})
    old = _places("old", 1.0).with_columns(polygon_ids=pl.lit(["way/99"]))
    return texts.join(old.drop("country"), how="cross")  # as v4.0.2, which had no country


@pytest.fixture
def inputs(tmp_path):
    """The staged extracts, ``texts/`` and the release of a small build: (work, texts, release)."""
    work, texts, release = tmp_path / "work", tmp_path / "texts", tmp_path / "release"

    def put(frame: pl.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path)

    for stem, ids in {"b-latest": [7], "a-latest": [9, 11]}.items():
        rows = EXTRACTED.head(1).select(pl.exclude("osm_id")).join(pl.DataFrame({"osm_id": ids}), how="cross")
        rows = rows.select(EXTRACTED.columns)
        staged, links = rebuild.stage(
            {source: rows if source == "website" else rows.head(0) for source in rebuild.extract.Source}, stem
        )
        put(staged, work / "stage" / f"{stem}.parquet")
        items = pl.DataFrame({"polygon_id": [f"way/{ids[0]}"], "wikidata": ["Q1"]})
        put(items, work / "items" / f"{stem}.parquet")
        put(links.with_columns(doc_key=pl.lit(f"https://{stem[0]}.org")), work / "links" / f"{stem}.parquet")
    documents = {"document_id": ["Q1", "Q2", "Q3"], "revision_id": [7, 7, 8]}
    article = pl.DataFrame(documents).with_columns(language=pl.lit("en"), project=pl.lit("wikipedia"))
    put(article, texts / "texts/wikipedia/documents/0.parquet")
    put(article.head(0), texts / "texts/wikivoyage/documents/0.parquet")
    area_ids = [14, 18, 14]  # twice the ids of ways 7, 9 and 7
    put(
        pl.DataFrame({"document_id": ["Q1", "Q2", "Q3"], "osm_id": area_ids}).with_columns(
            polygon_id=pl.format("b-latest:way:{}", "osm_id"), osm_type=pl.lit("way")
        ),
        texts / "texts/osm/wiki_links/0.parquet",
    )
    tags = {"description_identity": ["d"], "osm_type": ["way"], "osm_id": [11], "sentences": [["One."]]}
    put(pl.DataFrame(tags), texts / "texts/osm/descriptions/0.parquet")
    put(FACTS, texts / "texts/wikidata/facts/0.parquet")
    # Two files: the shared permalink's rows are in both, and position 1001 is only tried if both count.
    first = [("p1", "wikipedia", ALONE), (_row_id("wikipedia", "Q1", 0), "wikipedia", SHARED)]
    second = [
        (_row_id("wikipedia", "Q2", 1 + rebuild.SLACK), "wikipedia", SHARED),
        ("p2", "wikipedia", ALONE),
    ]
    for i, rows in enumerate([first, second]):
        put(_release_rows(rows), release / f"data/wikipedia/eng_Latn/{i}.parquet")
    websites = [
        ("w1", "website", "https://b.org"),
        ("w2", "website", "https://gone.org"),
        ("w3", "website", "https://a.org"),
    ]
    put(_release_rows(websites), release / "data/website/eng_Latn/0.parquet")
    put(
        _release_rows([(_row_id("osm_description", "d", 0), "osm_description", "u")]),
        release / "data/osm_description/eng_Latn/0.parquet",
    )
    square = shapely.to_wkb(shapely.multipolygons([shapely.box(0, 0, 1, 1)]))
    published = (
        _places("old", 1.0)
        .drop("polygon_ids")
        .with_columns(
            polygon_id=pl.lit("way/99"),
            osm_type=pl.lit("way"),
            osm_id=pl.lit(99, pl.Int64),
            geometry=pl.lit(square),
        )
    )
    put(published, release / "polygons/shapes/0.parquet")
    return work, texts, release


def test_the_build_gives_every_row_its_places_in_order_of_region(inputs):
    work, texts, release = inputs
    report = rebuild.build(5, work, texts, release)
    assert report["problems"] == []
    assert not (work / "spilled").exists()
    read = lambda table: pl.read_parquet(work / "out" / table)  # noqa: E731
    articles = read("data/wikipedia/eng_Latn")
    first, second = _row_id("wikipedia", "Q1", 0), _row_id("wikipedia", "Q2", 1 + rebuild.SLACK)
    # Within a region: the order of the release, then the rows whose permalink several documents share.
    assert articles.select("id", "region", "polygon_ids").rows() == [
        (second, "a", ["way/9"]),
        ("p1", "b", ["way/7"]),
        ("p2", "b", ["way/7"]),
        (first, "b", ["way/7"]),
    ]
    assert articles["text"].to_list() == [f"text of {i}" for i in articles["id"]]
    assert read("data/website/eng_Latn").select("id", "region", "polygon_ids").rows() == [
        ("w3", "a", ["way/11", "way/9"]),
        ("w1", "b", ["way/7"]),
        ("w2", "old", ["way/99"]),
    ]
    square = shapely.multipolygons([shapely.box(0, 0, 1, 1)])
    kept = read("data/website/eng_Latn").filter(id="w2")
    assert kept.select("lat", "lon", "area_m2").row(0) == rebuild.place(square)  # not the place it had
    assert read("data/osm_description/eng_Latn")["polygon_ids"].to_list() == [["way/11"]]
    assert json.loads((work / "out/provenance/v5/rebuild.json").read_text()) == report


def test_the_build_gives_each_text_the_ids_of_the_polygons(inputs):
    work, texts, release = inputs
    rebuild.build(5, work, texts, release)
    read = lambda name: pl.read_parquet(work / "out/texts/osm" / name)  # noqa: E731
    assert read("wiki_links").select("document_id", "polygon_id").rows() == [
        ("Q1", "way/7"),
        ("Q2", "way/9"),
        ("Q3", "way/7"),
    ]
    assert read("descriptions")["polygon_id"].to_list() == ["way/11"]
    assert read("website_links").rows() == [
        ("way/11", "https://a.org"),
        ("way/9", "https://a.org"),
        ("way/7", "https://b.org"),
        ("way/99", "https://gone.org"),
    ]


def test_the_build_gives_each_polygon_the_facts_of_its_item(inputs):
    work, texts, release = inputs
    rebuild.build(5, work, texts, release)
    found = pl.read_parquet(work / "out/polygons/wikidata")
    assert found.select("polygon_id", "property", "value").rows() == [
        ("way/7", "instance of", "farmhouse"),
        ("way/9", "instance of", "farmhouse"),
    ]


def test_a_build_on_its_own_texts_gives_the_same_places(inputs):
    work, texts, release = inputs
    rebuild.build(5, work, texts, release)
    tables = ("data/wikipedia/eng_Latn", "texts/osm/wiki_links", "texts/osm/descriptions")
    first = [pl.read_parquet(work / "out" / table) for table in tables]
    shutil.copytree(work / "out/texts", texts / "texts", dirs_exist_ok=True)
    for old in ("wiki_links", "descriptions"):
        (texts / f"texts/osm/{old}/0.parquet").unlink()
    rebuild.build(5, work, texts, release)
    for table, before in zip(tables, first, strict=True):
        assert pl.read_parquet(work / "out" / table).equals(before)


def test_the_build_writes_every_polygon_with_its_geometry(inputs):
    work, texts, release = inputs
    report = rebuild.build(5, work, texts, release)
    polygons = pl.read_parquet(work / "out/polygons/shapes")
    assert polygons.columns == assemble.POLYGON_COLUMNS
    assert polygons.select("region", "polygon_id").rows() == [
        ("a", "way/11"),
        ("a", "way/9"),
        ("b", "way/7"),
        ("old", "way/99"),  # the page w2 is on it, and no extract holds it
    ]
    geometries = shapely.from_wkb(polygons["geometry"].to_numpy())
    assert shapely.area(geometries).tolist() == pytest.approx([1e-4, 1e-4, 1e-4, 1.0])
    assert report["polygons"] == {
        "before": 1, "after": 4, "gone": 0, "gone_were_area_ids": 0, "added": 3, "added_were_area_ids": 0,
    }  # fmt: skip
    assert report["carried"] == {"rows": 1, "documents": 1, "polygons": 1, "by_source": {"website": 1}}


def test_the_build_reports_an_article_without_places_an_unknown_source_and_a_changed_column(
    inputs, monkeypatch
):
    work, texts, release = inputs
    (work / "spilled").mkdir()
    (work / "spilled" / "left.parquet").write_bytes(b"half a file")  # by a killed job
    odd = _release_rows([("g1", "geograph", "https://g"), ("lost", "wikipedia", "https://lost")])
    odd.write_parquet(release / "data/wikipedia/eng_Latn/2.parquet")
    by_region = rebuild._by_region
    monkeypatch.setattr(
        rebuild, "_by_region", lambda spilled: (f.with_columns(text=pl.lit("x")) for f in by_region(spilled))
    )
    problems = rebuild.build(5, work, texts, release)["problems"]
    assert "data/wikipedia/eng_Latn: unknown sources ['geograph']" in problems
    assert any(
        p.startswith("data/wikipedia/eng_Latn: 2 rows without places, in 2 documents") for p in problems
    )
    assert sum(p.endswith(": columns other than the places changed") for p in problems) == 3


def test_rows_come_back_by_whole_regions_a_few_at_a_time(tmp_path):
    rows = pl.DataFrame(
        {"region": ["b", "a", "c", "a", "d", "b"], "_shared": [False, True, False, False, False, False]}
    )
    rows = rows.with_row_index("_row")
    rows.head(3).write_parquet(tmp_path / "0.parquet")
    rows.tail(3).write_parquet(tmp_path / "1.parquet")
    frames = list(rebuild._by_region(tmp_path, size=3))
    assert [frame["region"].to_list() for frame in frames] == [["a", "a", "b", "b"], ["c", "d"]]
    assert all(frame.columns == ["region"] for frame in frames)


Download = tuple[str, str, Path, list[str]]
Commit = tuple[int, list[str], list[str]]


def _fake_hub(monkeypatch, inputs) -> tuple[list[Download], list[Commit]]:
    """The Hub of ``rebuild.run``: ``inputs`` for its downloads; returns the downloads and the commits."""
    _, texts, release = inputs
    downloads: list[Download] = []
    commits: list[Commit] = []

    def snapshot(repo, rev, dest, patterns):
        downloads.append((repo, rev, dest, patterns))
        return texts if rev == "head of 5" else release

    monkeypatch.setattr(rebuild, "stage_all", lambda work, workers: None)
    monkeypatch.setattr(rebuild.hub, "pull_request_revision", lambda repo, pr: f"head of {pr}")
    monkeypatch.setattr(rebuild.hub, "revision_of", lambda repo, ref: f"commit of {ref}")
    monkeypatch.setattr(rebuild.hub, "snapshot", snapshot)
    monkeypatch.setattr(
        rebuild.hub, "list_files", lambda repo, rev: frozenset({"data/old.parquet", "README.md"})
    )
    monkeypatch.setattr(rebuild.hub, "operations", lambda adds, stale: (sorted(adds), stale))
    monkeypatch.setattr(
        rebuild.hub, "commit_to_pr", lambda repo, pr, operations, message: commits.append((pr, *operations))
    )
    return downloads, commits


def test_run_builds_from_the_pull_request_and_the_release_then_commits_to_it(inputs, monkeypatch):
    work = inputs[0]
    downloads, commits = _fake_hub(monkeypatch, inputs)
    report = rebuild.run(5, work, 2)
    assert report["problems"] == []
    assert downloads == [
        (rebuild.REPO, "head of 5", work / "texts", list(rebuild.TEXTS)),
        (rebuild.REPO, "commit of v4.0.2", work / "release", ["data/*", "polygons/shapes/*"]),
    ]
    one = "train-00000-of-00001.parquet"
    folders = [
        "data/osm_description/eng_Latn",
        "data/website/eng_Latn",
        "data/wikipedia/eng_Latn",
        "polygons/shapes",
        "polygons/wikidata",
    ]
    texts_osm = [f"texts/osm/{name}/{one}" for name in ("descriptions", "website_links", "wiki_links")]
    added = [*(f"{folder}/{one}" for folder in folders), "provenance/v5/rebuild.json", *texts_osm]
    assert commits == [(5, added, ["data/old.parquet"])]


def test_run_commits_nothing_when_a_row_lost_its_places(inputs, monkeypatch):
    work, _, release = inputs
    _, commits = _fake_hub(monkeypatch, inputs)
    lost = _release_rows([("lost", "wikipedia", "https://lost")])
    lost.write_parquet(release / "data/wikipedia/eng_Latn/2.parquet")
    with pytest.raises(SystemExit, match=r"^v5.0 rebuild: data/wikipedia/eng_Latn: 1 rows without places"):
        rebuild.run(5, work, 2)
    assert commits == []


def test_a_run_says_where_it_is(inputs, monkeypatch, capsys):
    _fake_hub(monkeypatch, inputs)
    assert rebuild.run(5, inputs[0], 2)["pr"] == 5
    said = "".join(capsys.readouterr())
    for line in (
        "polygons kept and documents placed: started",
        "folders of data/ rewritten: started, 3 to do",
        "pieces of the polygon table: started",
        "extracts staged; downloading texts/ and the release",
        "texts/ and the release downloaded; reading links",
        "3 polygons, 6 documents placed; rewriting data/",
        "the places of each text and the facts of each place written: started",
        "data/wikipedia/eng_Latn: 4 rows, 0 carried with their release polygons",
        "data/website/eng_Latn: 3 rows, 1 carried with their release polygons",
    ):
        assert f"Z {line}\n" in said


def test_the_rows_of_a_region_keep_the_order_of_the_files_of_the_release(inputs):
    work, texts, release = inputs
    folder = release / "data/wikipedia/eng_Latn"
    alone = [_release_rows([(name, "wikipedia", ALONE)]) for name in ("p1", "p2", "p3", "p4")]
    pl.concat(alone[:3]).write_parquet(folder / "0.parquet")
    alone[3].write_parquet(folder / "1.parquet")
    rebuild.build(5, work, texts, release)
    assert pl.read_parquet(work / "out/data/wikipedia/eng_Latn")["id"].to_list() == ["p1", "p2", "p3", "p4"]


def test_an_unknown_source_is_reported_from_any_file(inputs):
    work, texts, release = inputs
    odd = _release_rows([("g1", "geograph", "https://g")])
    odd.write_parquet(release / "data/wikipedia/eng_Latn/00.parquet")  # not the last file
    problems = rebuild.build(5, work, texts, release)["problems"]
    assert "data/wikipedia/eng_Latn: unknown sources ['geograph']" in problems


def test_the_polygon_table_is_a_geoparquet_file_in_small_row_groups(inputs, monkeypatch):
    work, texts, release = inputs
    monkeypatch.setattr(rebuild, "SHAPE_ROW_GROUP", 3)
    rebuild.build(5, work, texts, release)
    [path] = (work / "out/polygons/shapes").iterdir()
    written = pq.ParquetFile(path)
    assert written.metadata.num_row_groups == 2
    assert json.loads(written.metadata.metadata[b"geo"])["primary_column"] == "geometry"


def test_extracts_are_staged_from_one_commit_by_new_processes(tmp_path, monkeypatch):
    asked = []

    class Pool(ThreadPoolExecutor):
        def __init__(self, workers, *, mp_context):
            asked.append((workers, mp_context.get_start_method()))
            super().__init__(workers)

    def download(repo, name, revision, dest):
        asked.append((repo, name, revision, dest))
        (tmp_path / "index.csv").write_text("file\na-latest.osm.pbf\nb-latest.osm.pbf\n")
        return tmp_path / "index.csv"

    monkeypatch.setattr(rebuild, "ProcessPoolExecutor", Pool)
    monkeypatch.setattr(rebuild.hub, "download", download)
    monkeypatch.setattr(rebuild, "_stage_extract", _staged_nothing)
    rebuild.stage_all(tmp_path, 2, ["a"])
    source = rebuild.geofabrik
    assert asked == [(source.EXTRACTS, source.INDEX, source.EXTRACTS_REVISION, tmp_path), (2, "spawn")]
    with pytest.raises(CannotRunError, match=r"^No such region: y-latest, z-latest\.$") as e:
        rebuild.stage_all(tmp_path, 2, ["z", "a", "y"])
    assert e.value.do == f"Pick a name from {source.INDEX}, such as andorra."


def _staged_nothing(stem: str, work: Path, index: Path) -> None:
    assert (stem, index) == ("a-latest", work / "index.csv")
