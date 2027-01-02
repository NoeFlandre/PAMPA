import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
import shapely
from hypothesis import given
from hypothesis import strategies as st
from typer.testing import CliRunner

from pampa_corpus import cli, extract, geofabrik

FIXTURE = Path(__file__).parent / "data" / "extract.osm"
SQUARE = shapely.box(0, 0, 0.01, 0.01)
TWO_SQUARES = shapely.MultiPolygon([SQUARE, shapely.box(0.03, 0, 0.04, 0.01)])
BOW_TIE = shapely.Polygon([(0, 0), (1, 1), (1, 0), (0, 1)])
SLIVER = shapely.Polygon([(0, 0), (1, 0), (2, 0)])  # invalid, and empty once repaired
ACROSS = shapely.box(-179.99, 1, 179.99, 1.01)  # the ring of a square that crosses the antimeridian
HOLE_ACROSS = shapely.Polygon(  # an invalid polygon whose hole alone crosses the antimeridian
    SQUARE.exterior.coords, [[(-179.5, -1), (179.5, -1), (179.5, 1), (-179.5, 1)]]
)


# --- description: a non-blank description or description:<suffix> ----------------------------------------


@pytest.mark.parametrize(
    ("tags", "kept"),
    [
        ({"description": "A park"}, True),
        ({"description": " \t\n\u3000"}, False),  # blank: Unicode whitespace only
        ({"description": ""}, False),
        ({"description:en": "A park"}, True),
        ({"description:fr": " ", "description:en": "A park"}, True),
        ({"description:en": "\u00a0"}, False),
        ({"description:": "A park"}, False),  # no suffix
        ({"descriptions": "A park", "note:description": "A park"}, False),
        ({"name": "A park"}, False),
    ],
)
def test_the_description_rule(tags, kept):
    assert extract.description(tags) is kept


# --- website: a non-blank website or contact:website -----------------------------------------------------


@pytest.mark.parametrize(
    ("tags", "kept"),
    [
        ({"website": "https://example.org"}, True),
        ({"contact:website": "https://example.org"}, True),
        ({"website": " ", "contact:website": "example.org"}, True),
        ({"website": " \u00a0\u200b\u200c\u200d\u2060\ufeff\t"}, False),  # blank, invisible characters too
        ({"website": ""}, False),
        ({"contact:phone": "+33 1", "url": "https://example.org"}, False),
        ({"wikidata": "Q1"}, False),  # the website dataset publishes only polygons with a website
    ],
)
def test_the_website_rule(tags, kept):
    assert extract.website(tags) is kept


# --- wiki: valid Wikidata ids, or a valid Wikipedia reference -------------------------------------------


@pytest.mark.parametrize(
    ("tags", "kept"),
    [
        ({"wikidata": "Q42"}, True),
        ({"wikidata": " Q42 ; Q7 "}, True),
        ({"wikidata": "Q42;"}, False),  # an empty part makes the whole value invalid
        ({"wikidata": "Q42;q7"}, False),
        ({"wikidata": "Q0"}, False),
        ({"wikidata": "  "}, False),
        ({"wikidata": "Q42", "wikipedia": "nonsense"}, True),
        ({"wikipedia": "en:Douglas Adams"}, True),
        ({"wikipedia": "  ; en:Douglas_Adams"}, True),  # one valid part is enough
        ({"wikipedia": "zh-min-nan:Tâi-oân"}, True),
        ({"wikipedia": "pt_BR:Brasil"}, True),
        ({"wikipedia": "en:Category:Forests"}, True),  # only the first colon ends the language
        ({"wikipedia": "Douglas Adams"}, False),  # no language
        ({"wikipedia": "see en:Paris"}, False),  # parts are cut at semicolons, not at spaces
        ({"wikipedia": "english:Douglas Adams"}, False),  # not a language code
        ({"wikipedia": "en:"}, False),
        ({"wikipedia": "en:%20_"}, False),  # a blank title once decoded
        ({"wikipedia": "en::Douglas Adams"}, False),
        ({"wikipedia": " \t"}, False),
        ({"wikipedia:fr": "Paris"}, True),
        ({"wikipedia:fr": " "}, False),
        ({"wikipedia:": "Paris"}, False),
        ({"wikipedia:français": "Paris"}, False),
        ({"wikipedia": "https://en.wikipedia.org/wiki/Paris"}, True),
        ({"wikipedia": "https://fr.m.wikipedia.org/wiki/Paris"}, True),
        ({"wikipedia:fr": "https://fr.wikipedia.org/wiki/Paris"}, True),
        ({"wikipedia:de": "https://fr.wikipedia.org/wiki/Paris"}, False),  # the languages disagree
        ({"wikipedia": "https://example.org/wiki/Paris"}, False),
        ({"wikipedia:fr": "https://example.org/wiki/Paris"}, True),  # read as a title, as upstream did
        ({"wikipedia": "https://wikipedia.org/wiki/Paris"}, False),
        ({"wikipedia": "https://en.wikipedia.org/w/index.php?title=Paris"}, False),
        ({"wikipedia_1": "en:Paris", "wikimedia_commons": "Category:Paris"}, False),
        ({"name": "Paris"}, False),
        ({"wikipedia": "https://[en.wikipedia.org/wiki/Paris"}, False),  # not a URL Python can read
        ({"wikipedia:fr": "//["}, True),  # read as a title
    ],
)
def test_the_wiki_rule(tags, kept):
    assert extract.wiki(tags) is kept


# --- geometry and object type ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("geometry", "kept"),
    [
        (SQUARE, True),
        (TWO_SQUARES, True),
        (BOW_TIE, False),
        (shapely.Polygon(), False),
        (shapely.Point(0, 0), False),
    ],
)
def test_the_description_shape(geometry, kept):
    assert extract.description_shape("relation", geometry) is kept


@pytest.mark.parametrize(
    ("osm_type", "geometry", "kept"),
    [
        ("way", SQUARE, True),
        ("way", BOW_TIE, True),  # repaired, as upstream did
        ("way", SLIVER, False),
        ("way", shapely.Polygon(), False),
        ("way", shapely.MultiPolygon([SQUARE, shapely.box(179.5, 0, 179.6, 1)]), True),
        ("relation", SQUARE, False),
    ],
)
def test_the_website_shape(osm_type, geometry, kept):
    assert extract.website_shape(osm_type, geometry) is kept


def test_a_ring_of_exactly_half_a_turn_is_not_across_the_antimeridian():
    assert not extract.across_antimeridian(shapely.box(-90, 0, 90, 1))
    assert extract.across_antimeridian(shapely.box(-90, 0, 91, 1))


@pytest.mark.parametrize(
    ("osm_type", "geometry", "kept"),
    [
        ("way", SQUARE, True),
        ("way", TWO_SQUARES, True),
        ("relation", TWO_SQUARES, True),
        ("relation", shapely.MultiPolygon([SQUARE]), False),
        ("relation", SQUARE, False),
    ],
)
def test_the_wiki_shape(osm_type, geometry, kept):
    assert extract.wiki_shape(osm_type, geometry) is kept


# --- the driver, on osmium's COPY rows -------------------------------------------------------------------


def _copy(tags: dict[str, str]) -> str:
    """A tags field as ``osmium export -f pg`` writes it: JSON, its backslashes doubled."""
    return json.dumps(tags, ensure_ascii=False, separators=(",", ":")).replace("\\", "\\\\")


def _rows(*polygons: tuple[str, int, dict[str, str], str]) -> bytes:
    """COPY lines: hex WKB, type, id, tags."""
    return b"".join(
        f"{wkb}\t{kind}\t{osm_id}\t{_copy(tags)}\n".encode() for kind, osm_id, tags, wkb in polygons
    )


def _hex(geometry: shapely.Geometry) -> str:
    return str(shapely.to_wkb(shapely.MultiPolygon([geometry]), hex=True, include_srid=True))


def _fake_osmium(monkeypatch, output: bytes, code: int = 0) -> None:
    script = f"import sys; sys.stdout.buffer.write({output!r}); sys.exit({code})"
    monkeypatch.setattr(geofabrik, "export_command", lambda pbf: [sys.executable, "-c", script])


NAME = 'a "b" c\\d\te\nf'


def test_extract_writes_the_polygons_a_source_keeps(tmp_path, monkeypatch):
    _fake_osmium(
        monkeypatch,
        _rows(
            ("way", 1, {"name": NAME, "description": "d"}, _hex(SQUARE)),
            ("way", 2, {"name": "no description"}, _hex(SQUARE)),
            ("way", 3, {"description": " "}, _hex(SQUARE)),
            ("way", 4, {"description": "a bow tie"}, _hex(BOW_TIE)),
            ("relation", 5, {"description:en": "d"}, _hex(SQUARE)),
            ("relation", 6, {"description": "broken geometry"}, "0106000020E6"),
        ),
    )
    out = tmp_path / "polygons" / "x.parquet"
    assert extract.extract(Path("x.osm.pbf"), extract.Source.DESCRIPTION, out) == 2
    polygons = pl.read_parquet(out)
    assert polygons.schema == pl.Schema(extract.SCHEMA)
    assert polygons.select("osm_type", "osm_id", "name").rows() == [("way", 1, NAME), ("relation", 5, None)]
    assert json.loads(polygons["tags"][0]) == {"name": NAME, "description": "d"}
    assert shapely.from_wkb(polygons["geometry"][0]).equals(SQUARE)


def test_extract_all_applies_every_rule_to_one_export(monkeypatch, steps):
    runs = []
    output = _rows(
        ("way", 1, {"description": "d", "website": "https://a.org", "wikidata": "Q1"}, _hex(SQUARE)),
        ("relation", 2, {"website": "https://b.org"}, _hex(SQUARE)),  # website keeps no relation
    )
    script = f"import sys; sys.stdout.buffer.write({output!r})"
    monkeypatch.setattr(
        geofabrik, "export_command", lambda pbf: runs.append(pbf) or [sys.executable, "-c", script]
    )
    kept = extract.extract_all(Path("x.osm.pbf"))
    assert runs == [Path("x.osm.pbf")]
    assert {source: frame["osm_id"].to_list() for source, frame in kept.items()} == {
        extract.Source.DESCRIPTION: [1],
        extract.Source.WEBSITE: [1],
        extract.Source.WIKI: [1],
    }
    assert all(frame.schema == pl.Schema(extract.SCHEMA) for frame in kept.values())
    assert {"pieces of x.osm.pbf read: started"} <= steps()


def test_extract_writes_a_source_without_polygons(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("relation", 1, {"website": "https://example.org"}, _hex(SQUARE))))
    out = tmp_path / "x.parquet"
    assert extract.extract(Path("x.osm.pbf"), extract.Source.WEBSITE, out) == 0
    assert pl.read_parquet(out).schema == pl.Schema(extract.SCHEMA)


def test_extract_fails_when_osmium_fails(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, b"", code=3)
    with pytest.raises(subprocess.CalledProcessError):
        extract.extract(Path("x.osm.pbf"), extract.Source.WIKI, tmp_path / "x.parquet")
    assert not (tmp_path / "x.parquet").exists()


def test_the_extract_command(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("way", 1, {"wikidata": "Q1"}, _hex(SQUARE))))
    out = tmp_path / "wiki.parquet"
    result = CliRunner().invoke(cli.app, ["extract", "--source", "wiki", "x.osm.pbf", str(out)])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-1] == "1 wiki polygons"
    assert pl.read_parquet(out)["osm_id"].to_list() == [1]


# --- the real osmium, on every keep and drop case of tests/data/extract.osm -----------------------------


# CI installs osmium-tool, so there a missing osmium fails these tests instead of skipping them (#434).
@pytest.mark.skipif(shutil.which("osmium") is None and not os.environ.get("CI"), reason="needs osmium-tool")
@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # Open way 2, way 3 of two distinct nodes, area=no way 4, bow-tie way 5, route relation 3 and
        # unclosed relation 4 never leave osmium. Way 6 crosses the antimeridian: no source keeps it.
        (extract.Source.DESCRIPTION, [("way", 1), ("relation", 1), ("relation", 2), ("relation", 5)]),
        (extract.Source.WEBSITE, [("way", 1)]),  # no relation
        (extract.Source.WIKI, [("way", 1), ("relation", 5)]),  # relation 5 has two outer rings
    ],
)
def test_extract_reads_a_real_extract(tmp_path, source, kept):
    out = tmp_path / f"{source}.parquet"
    extract.extract(FIXTURE, source, out)
    polygons = pl.read_parquet(out)
    assert polygons.select("osm_type", "osm_id").rows() == kept
    assert polygons["name"][0] == NAME


@pytest.mark.parametrize(
    "polygons",
    [
        [("way", 1, {"name": "no description"}, _hex(SQUARE))],  # no polygon carries the marker
        [("way", 3, {"description": " "}, _hex(SQUARE))],  # one carries it and is dropped
        [("relation", 5, {"description:en": "d"}, _hex(SQUARE))],  # one is kept, without a name
    ],
)
def test_select_keeps_the_schema_whatever_it_keeps(polygons):
    # Each chunk's columns keep their types even when every value is missing, so chunks concatenate.
    selected = extract.select(geofabrik.rows(_rows(*polygons)), extract.RULES[extract.Source.DESCRIPTION])
    assert selected.schema == pl.Schema(extract.SCHEMA)


# --- broken input ----------------------------------------------------------------------------------------


@pytest.mark.parametrize("source", list(extract.Source))
@pytest.mark.parametrize(
    "geometry", [shapely.Polygon(), shapely.MultiPolygon(), SLIVER, ACROSS, HOLE_ACROSS, None]
)
def test_no_source_keeps_a_polygon_without_an_area_or_wrapped_around_the_globe(source, geometry):
    tags = {"description": "x", "website": "https://x.org", "wikidata": "Q1"}
    assert not extract.RULES[source].keeps("way", tags, geometry)


@given(
    st.dictionaries(
        st.sampled_from(["description", "website", "wikidata", "wikipedia", "wikipedia:fr", "name"]),
        st.text(max_size=15) | st.text('\\"\n\t:/[]QfrW ;%', max_size=10),
    )
)
def test_any_tags_survive_the_trip_through_osmiums_rows(tags):
    polygons = geofabrik.rows(_rows(("way", 7, tags, _hex(SQUARE))))
    assert [json.loads(text) for text in polygons["tags"]] == [tags]
    for rule in extract.RULES.values():
        assert extract.select(polygons, rule).height <= 1


# --- the shared rule: the same objects for every source --------------------------------------------------

EVERY_TAG = {"description": "x", "website": "https://x.org", "wikidata": "Q1"}


@pytest.mark.parametrize("source", list(extract.Source))
@pytest.mark.parametrize(
    ("osm_type", "tags", "geometry", "kept"),
    [
        ("relation", {"natural": "water"}, SQUARE, True),  # a lake with one outer ring
        ("relation", {"natural": "water"}, TWO_SQUARES, True),
        ("way", {"natural": "water"}, SQUARE, True),
        ("relation", {"boundary": "protected_area"}, SQUARE, True),
        ("way", {}, BOW_TIE, True),  # repaired
        ("relation", {"boundary": "administrative"}, SQUARE, False),  # a town
        ("relation", {"boundary": "administrative"}, TWO_SQUARES, False),
        ("way", {"boundary": "administrative"}, SQUARE, False),
        ("relation", {"boundary": "cadastral"}, SQUARE, False),
        ("relation", {"boundary": "local_authority"}, SQUARE, False),
        ("relation", {}, SLIVER, False),
        ("relation", {}, ACROSS, False),
        ("relation", {}, shapely.Point(0, 0), False),
        ("relation", {}, None, False),
    ],
)
def test_the_shared_rule_is_the_same_for_every_source(source, osm_type, tags, geometry, kept):
    assert extract.SHARED_RULES[source].keeps(osm_type, EVERY_TAG | tags, geometry) is kept


@pytest.mark.parametrize("source", list(extract.Source))
def test_the_shared_rule_still_asks_for_the_tag_of_the_source(source):
    assert not extract.SHARED_RULES[source].keeps("relation", {"natural": "water"}, SQUARE)


def test_the_published_rules_stay_the_default(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("relation", 1, EVERY_TAG, _hex(SQUARE))))
    published = extract.extract_all(Path("x.osm.pbf"))
    assert {source: frame.height for source, frame in published.items()} == {
        extract.Source.DESCRIPTION: 1, extract.Source.WEBSITE: 0, extract.Source.WIKI: 0,
    }  # fmt: skip
    _fake_osmium(monkeypatch, _rows(("relation", 1, EVERY_TAG, _hex(SQUARE))))
    shared = extract.extract_all(Path("x.osm.pbf"), extract.SHARED_RULES)
    assert [frame.height for frame in shared.values()] == [1, 1, 1]


def test_compare_counts_the_polygons_gained_and_lost(monkeypatch):
    lake, town = EVERY_TAG | {"natural": "water"}, EVERY_TAG | {"boundary": "administrative"}
    polygons = [("way", 1, lake), ("relation", 1, lake), ("relation", 2, town), ("way", 2, town)]
    _fake_osmium(monkeypatch, _rows(*((*polygon, _hex(SQUARE)) for polygon in polygons)))
    assert extract.compare(Path("x.osm.pbf")) == [
        extract.Change(extract.Source.DESCRIPTION, published=4, shared=2, gained=0, lost=2),
        extract.Change(extract.Source.WEBSITE, published=2, shared=2, gained=1, lost=1),
        extract.Change(extract.Source.WIKI, published=2, shared=2, gained=1, lost=1),
    ]


def test_gained_are_the_polygons_that_only_the_shared_rule_keeps(monkeypatch):
    town = EVERY_TAG | {"boundary": "administrative"}
    polygons = [("way", 1, EVERY_TAG), ("relation", 1, EVERY_TAG), ("relation", 2, town)]
    _fake_osmium(monkeypatch, _rows(*((*polygon, _hex(SQUARE)) for polygon in polygons)))
    gained = extract.gained(Path("x.osm.pbf"))
    assert {source: frame.select("osm_type", "osm_id").rows() for source, frame in gained.items()} == {
        extract.Source.DESCRIPTION: [],
        extract.Source.WEBSITE: [("relation", 1)],
        extract.Source.WIKI: [("relation", 1)],
    }
    assert all(frame.schema == pl.Schema(extract.SCHEMA) for frame in gained.values())


def test_the_extract_compare_command(monkeypatch):
    _fake_osmium(monkeypatch, _rows(("relation", 1, EVERY_TAG, _hex(SQUARE))))
    result = CliRunner().invoke(cli.app, ["extract-compare", "x.osm.pbf"])
    assert result.exit_code == 0, result.output
    assert result.output.splitlines()[-3:] == [
        "description: 1 published, 1 with the shared rule, 0 gained, 0 lost",
        "website: 0 published, 1 with the shared rule, 1 gained, 0 lost",
        "wiki: 0 published, 1 with the shared rule, 1 gained, 0 lost",
    ]


# CI installs osmium-tool, so there a missing osmium fails these tests instead of skipping them (#434).
@pytest.mark.skipif(shutil.which("osmium") is None and not os.environ.get("CI"), reason="needs osmium-tool")
def test_the_shared_rule_reads_a_real_extract():
    kept = [("way", 1), ("relation", 1), ("relation", 2), ("relation", 5)]
    polygons = extract.extract_all(FIXTURE, extract.SHARED_RULES)
    assert all(frame.select("osm_type", "osm_id").rows() == kept for frame in polygons.values())


@pytest.mark.parametrize(
    ("tags", "kept"),
    [
        ({"boundary": "administrative", "name": "x"}, False),
        ({"boundary": "protected_area", "name": "x"}, True),
        ({"name": "x"}, True),
        ({"boundary": "protected_area"}, False),
    ],
)
def test_a_rule_without_borders_keeps_what_the_rule_keeps_but_them(tags, kept):
    assert extract._no_border(lambda found: "name" in found)(tags) is kept


def test_an_address_that_cannot_be_read_has_no_part():
    assert extract._parsed("https://[fr.wikipedia.org/wiki/Lac") == ("",) * 6


@pytest.mark.parametrize("key", ["website", "fr", "note:fr"])
def test_only_a_wikipedia_tag_names_an_article(key):
    assert extract.wikipedia_pages({key: "Lac"}) == []


def test_an_address_without_a_scheme_is_a_title():
    assert extract._url_language("//fr.wikipedia.org/wiki/Lac") is None
    assert extract._url_language("https://fr.wikipedia.org/wiki/Lac") == "fr"


def test_the_marker_of_a_rule_is_plain_text():
    polygons = geofabrik.rows(
        _rows(("way", 1, {"a.c": "x"}, _hex(SQUARE)), ("way", 2, {"abc": "x"}, _hex(SQUARE)))
    )
    rule = extract.Rule(lambda _tags: True, lambda _type, _shape: True, '"a.c')
    assert extract.select(polygons, rule)["osm_id"].to_list() == [1]


def test_the_folder_of_the_output_is_made(tmp_path, monkeypatch):
    _fake_osmium(monkeypatch, _rows(("way", 1, EVERY_TAG, _hex(SQUARE))))
    out = tmp_path / "new" / "folder" / "x.parquet"
    assert extract.extract(Path("x.osm.pbf"), extract.Source.WIKI, out) == 1
    assert out.exists()
