"""Embedding the sample sentences with no stored vector, behind a canary."""

import re
from collections.abc import Sequence

import numpy as np
import polars as pl
import pytest
from pampa_common import harrier

from pampa_assessment import settings
from pampa_assessment.neighbours import embedding
from pampa_assessment.neighbours.embedding import (
    as_rows,
    canary_passes,
    canary_rows,
    cosines,
    embed_missing,
    missing_texts,
)


def pool() -> pl.DataFrame:
    return pl.DataFrame({"id": ["a", "b", "c", "d"], "text": ["one", "one", "two", "three"]})


def stored() -> pl.DataFrame:
    return pl.DataFrame({"id": ["a"]}).with_columns(
        pl.Series("vector", np.array([[1.0, 0.0]], dtype=np.float32))
    )


def encode(texts: Sequence[str]) -> np.ndarray:
    table = {"one": [1.0, 0.0], "two": [0.0, 1.0], "three": [0.6, 0.8]}
    return np.asarray([table[text] for text in texts], dtype=np.float32)


def test_missing_texts_skip_texts_that_share_a_stored_vector() -> None:
    assert missing_texts(pool(), stored())["text"].to_list() == ["two", "three"]


def test_cosines_compare_each_row() -> None:
    found = cosines(np.array([[1.0, 0.0], [0.0, 2.0]]), np.array([[1.0, 0.0], [1.0, 0.0]]))
    assert found.tolist() == pytest.approx([1.0, 0.0])


def test_canary_needs_every_vector_found_again() -> None:
    assert canary_passes(np.array([1.0, 0.9995]))
    assert not canary_passes(np.array([1.0, 0.95]))
    assert canary_passes(np.array([], dtype=np.float32))


def test_embed_missing_adds_one_vector_per_missing_text() -> None:
    filled, record = embed_missing(pool(), stored(), encode, batch=1)
    assert filled["id"].to_list() == ["a", "c", "d"]
    assert record["embedded"] == 2
    assert record["canary_rows"] == 1
    assert record["canary_min_cosine"] == pytest.approx(1.0)


def test_embed_missing_stops_when_the_canary_fails() -> None:
    def wrong(texts: Sequence[str]) -> np.ndarray:
        return np.tile(np.array([0.0, 1.0], dtype=np.float32), (len(texts), 1))

    with pytest.raises(RuntimeError, match="canary failed"):
        embed_missing(pool(), stored(), wrong)


def test_embed_missing_without_stored_vectors_embeds_every_text() -> None:
    filled, record = embed_missing(pool(), pl.DataFrame(schema={"id": pl.String}), encode)
    assert filled["id"].to_list() == ["a", "c", "d"]
    assert record["canary_rows"] == 0
    assert record["canary_min_cosine"] is None


def test_embed_missing_with_nothing_to_embed_returns_the_input() -> None:
    empty = pl.DataFrame(schema={"id": pl.String})
    filled, _ = embed_missing(pool().head(0), empty, encode)
    assert filled.height == 0


def test_as_rows_follow_the_stored_schema() -> None:
    rows = as_rows(["x"], np.array([[0.5, 0.5]]), stored())
    assert rows.schema == stored().schema


def test_the_embedding_model_and_the_stored_vectors_are_pinned_to_commits():
    assert re.fullmatch(r"[0-9a-f]{40}", harrier.REVISION)
    assert re.fullmatch(r"[0-9a-f]{40}", settings.EMBEDDINGS_REVISION)


def test_missing_texts_name_the_first_sentence_of_each_text() -> None:
    twice = pl.DataFrame({"id": ["a", "b", "c", "d"], "text": ["one", "two", "three", "two"]})
    assert missing_texts(twice, stored()).rows() == [("b", "two"), ("c", "three")]


def test_cosines_do_not_depend_on_the_length_of_the_vectors() -> None:
    found = cosines(np.array([[2.0, 0.0], [3.0, 4.0]]), np.array([[5.0, 0.0], [4.0, 3.0]]))
    assert found.dtype == np.float32
    assert found.tolist() == pytest.approx([1.0, 0.96])


def test_canary_needs_both_a_high_minimum_and_a_high_mean() -> None:
    low, mean = embedding.CANARY_MIN_COSINE, embedding.CANARY_MEAN_COSINE
    assert canary_passes(np.array([mean]))
    assert canary_passes(np.array([low, *[1.0] * 99]))
    assert not canary_passes(np.array([low, low]))
    assert not canary_passes(np.array([low - 0.01, *[1.0] * 999]))


def test_the_record_names_the_model_and_the_spread_of_the_canary() -> None:
    _, record = embed_missing(pool(), stored(), encode)
    assert record == {
        "model": harrier.MODEL,
        "canary_rows": 1,
        "canary_min_cosine": pytest.approx(1.0),
        "canary_mean_cosine": pytest.approx(1.0),
        "embedded": 2,
    }
    _, nothing = embed_missing(pool(), pl.DataFrame(schema={"id": pl.String}), encode)
    assert (nothing["canary_min_cosine"], nothing["canary_mean_cosine"]) == (None, None)


def test_as_rows_store_32_bit_floats_and_take_lists_when_the_store_holds_lists() -> None:
    matrix = np.array([[0.5, 0.5]], dtype=np.float64)
    assert as_rows(["x"], matrix, pl.DataFrame({"id": ["a"]})).schema["vector"] == pl.Array(pl.Float32, 2)
    lists = stored().cast({"vector": pl.List(pl.Float32)})
    assert as_rows(["x"], matrix, lists).schema["vector"] == pl.List(pl.Float32)


def test_the_canary_reads_each_text_once() -> None:
    sample = pl.DataFrame({"id": ["a", "b", "c"], "text": ["one", "one", "two"]})
    vectors = pl.DataFrame({"id": ["a", "b", "c"], "vector": [[1.0], [1.0], [2.0]]})
    assert canary_rows(sample, vectors)["text"].sort().to_list() == ["one", "two"]
