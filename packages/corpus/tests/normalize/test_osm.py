import json
from typing import Any

import polars as pl
from hypothesis import given
from hypothesis import strategies as st

from pampa_corpus.normalize.osm import (
    PRIMARY_KEYS,
    has_letters,
    polygon_id,
    primary_tag,
)


def _eval(expr: pl.Expr, **columns) -> list[Any]:
    return pl.DataFrame(columns).select(expr.alias("out"))["out"].to_list()


def test_polygon_id():
    assert _eval(polygon_id(pl.col("t"), pl.col("i")), t=["way", "relation"], i=[1, 22]) == [
        "way/1",
        "relation/22",
    ]


def test_primary_tag_follows_priority():
    tags = [
        '{"building":"yes","amenity":"school","landuse":"education"}',
        '{"building":"yes"}',
    ]
    assert _eval(primary_tag(pl.col("j")), j=tags) == [
        "landuse=education",
        "building=yes",
    ]


def test_primary_tag_tolerates_spaces_and_missing():
    assert _eval(primary_tag(pl.col("j")), j=['{"natural": "wood"}', '{"name":"x"}', None]) == [
        "natural=wood",
        None,
        None,
    ]


def test_primary_tag_matches_whole_key():
    assert _eval(primary_tag(pl.col("j")), j=['{"disused:shop":"bakery","shop":"bread"}']) == ["shop=bread"]


def test_has_letters():
    texts = ["-", "7", "ab", "a1", "Été", "東京", "• x"]
    assert _eval(has_letters(pl.col("t")), t=texts) == [
        False,
        False,
        True,
        False,
        True,
        True,
        False,
    ]


def test_has_letters_custom_minimum():
    assert _eval(has_letters(pl.col("t"), 1), t=["a", "1"]) == [True, False]


_KEYS = st.sampled_from([*PRIMARY_KEYS[:4], "name", "old:landuse"]) | st.text(max_size=6)
_VALUES = st.text(max_size=12) | st.text('\\"\n\t:{}', max_size=8)


@given(st.dictionaries(_KEYS, _VALUES, max_size=5), st.booleans())
def test_primary_tag_gives_the_value_as_it_was_tagged(tags, ascii_only):
    expected = next((f"{key}={tags[key]}" for key in PRIMARY_KEYS if key in tags), None)
    assert _eval(primary_tag(pl.col("j")), j=[json.dumps(tags, ensure_ascii=ascii_only)]) == [expected]
