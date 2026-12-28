"""The key of a text as a polars expression."""

import polars as pl

from pampa_common.digest import sha256_text
from pampa_common.text_keys import _hashed, text_key


def test_each_text_gets_its_hash_and_a_missing_text_none():
    texts = pl.DataFrame({"text": ["a", None, "\u00e9"]})
    keys = texts.select(key=text_key())
    assert keys["key"].to_list() == [sha256_text("a"), None, sha256_text("\u00e9")]


def test_an_empty_table_gives_an_empty_column_of_text():
    assert pl.DataFrame(schema={"text": pl.String}).select(text_key()).schema == {"text": pl.String}


def test_another_column_can_be_the_text_in_a_stream():
    rows = pl.LazyFrame({"text_en": ["b"]})
    assert rows.select(key=text_key("text_en")).collect(engine="streaming")["key"].to_list() == [
        sha256_text("b")
    ]


def test_the_keys_are_text_even_when_every_text_is_missing():
    assert _hashed(pl.Series([None], dtype=pl.String)).dtype == pl.String


def test_the_type_of_the_keys_is_known_before_any_text_is_read():
    texts = pl.LazyFrame(schema={"text": pl.String, "other": pl.Int64})
    assert texts.select(key=text_key(), n="other").collect_schema() == {"key": pl.String, "n": pl.Int64}
    keys = pl.LazyFrame({"text": [1]}, schema={"text": pl.Int64}).select(key=text_key())
    assert keys.collect_schema() == {"key": pl.String}
