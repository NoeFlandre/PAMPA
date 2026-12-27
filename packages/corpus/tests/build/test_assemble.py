import polars as pl

from pampa_corpus.build.assemble import (
    POLYGON_COLUMNS,
    doc_meta,
    pick_polygons,
    region_priority,
    row_id,
)


def test_region_priority_prefers_small_extracts_then_name():
    counts = pl.LazyFrame(
        {
            "stem": ["italy-latest", "centro-latest", "b-latest", "a-latest"],
            "n": [9, 2, 5, 5],
        }
    )
    out = region_priority(counts).collect().sort("priority")
    assert out["stem"].to_list() == [
        "centro-latest",
        "a-latest",
        "b-latest",
        "italy-latest",
    ]
    assert out["priority"].to_list() == [0, 1, 2, 3]


def _candidates():
    return pl.LazyFrame(
        {
            "polygon_id": ["way/1", "way/1", "way/1", "way/2"],
            "stem": ["italy-latest", "centro-latest", "centro-latest", "italy-latest"],
            "source": ["wiki", "description", "website", "website"],
            "name": ["from-italy", "from-desc", "from-web", "two"],
            "osm_tag": [None] * 4,
            "lat": [0.0] * 4,
            "lon": [0.0] * 4,
            "area_m2": [0.0] * 4,
            "geometry": [b""] * 4,
        }
    )


def test_pick_polygons_best_region_then_best_source():
    priority = pl.LazyFrame({"stem": ["centro-latest", "italy-latest"], "priority": [0, 1]})
    out = pick_polygons(_candidates(), priority).collect().sort("polygon_id")
    assert out["name"].to_list() == ["from-web", "two"]
    assert out["region"].to_list() == ["centro", "italy"]
    assert out["osm_type"].to_list() == ["way", "way"]
    assert out["osm_id"].to_list() == [1, 2]
    later = {"country", "continent", "geometry"}
    assert out.columns == [*(c for c in POLYGON_COLUMNS if c not in later), "source"]
    assert out["source"].to_list() == ["website", "website"]


def test_doc_meta_uses_first_sorted_polygon():
    links = pl.LazyFrame(
        {
            "doc_key": ["d", "d", "d", "e"],
            "polygon_id": ["way/9", "node/1", "way/9", "way/404"],
        }
    )
    polygons = pl.LazyFrame(
        {
            "polygon_id": ["node/1", "way/9"],
            "region": ["andorra", "italy"],
            "country": ["Andorra", "Italy"],
            "continent": ["Europe", "Europe"],
            "lat": [1.0, 2.0],
            "lon": [3.0, 4.0],
            "name": ["n", "w"],
            "osm_tag": ["a=b", "c=d"],
            "area_m2": [5.0, 6.0],
        }
    )
    out = doc_meta(links, polygons).collect()
    assert out.rows(named=True) == [
        {
            "doc_key": "d",
            "polygon_ids": ["node/1", "way/9"],
            "region": "andorra",
            "country": "Andorra",
            "continent": "Europe",
            "lat": 1.0,
            "lon": 3.0,
            "name": "n",
            "osm_tag": "a=b",
            "area_m2": 5.0,
        }
    ]


def test_row_id_is_stable_and_distinct():
    df = pl.DataFrame({"source": ["a", "a", "b"], "doc_key": ["d", "d", "d"], "position": [0, 1, 0]})
    ids = df.select(row_id()).to_series().to_list()
    assert len(set(ids)) == 3
    assert all(len(i) == 32 for i in ids)
    assert ids == df.select(row_id()).to_series().to_list()


def test_row_id_is_blake2b_of_unit_separated_key():
    df = pl.DataFrame({"source": ["wikipedia"], "doc_key": ["Q1:wikipedia:fr:10:99"], "position": [3]})
    assert df.select(row_id()).item() == "a177517a0cb77fb362d7a9b19545ad17"


def test_row_id_depends_on_document():
    df = pl.DataFrame({"source": ["a", "a"], "doc_key": ["d1", "d2"], "position": [0, 0]})
    assert df.select(row_id()).n_unique() == 2
