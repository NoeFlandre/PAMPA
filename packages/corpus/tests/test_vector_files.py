"""Vector files sorted by the region of their texts."""

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pampa_common import harrier
from pampa_common.digest import sha256_text
from pampa_common.layout import read_provenance
from pampa_common.vectors import vector_column

from pampa_corpus import vector_files
from pampa_corpus.publish import themes

TEXTS = pl.DataFrame(
    {"key": ["s", "a", "b", "c", "d"], "region": ["several", "austria", "austria", "portugal", "portugal"]}
)
VALUES = {key: [n, n + 0.5] for n, key in enumerate("abcds")}


def _table(keys: str) -> pa.Table:
    vectors = np.array([VALUES.get(key, [9, 9]) for key in keys], np.float32).reshape(-1, 2)
    return pa.table({"key": pa.array(list(keys), pa.string()), "vector": vector_column(vectors)})


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(vector_files, "ROWS_PER_FILE", 2)


def test_a_text_has_the_region_of_its_rows_or_several_and_those_come_first():
    rows = pl.LazyFrame(
        {
            "text": ["far", "near", "far", "near", "both", None, "both"],
            "region": ["zimbabwe", "albania", "zimbabwe", "albania", "austria", "austria", "portugal"],
        }
    )
    assert vector_files.homes(rows).rows() == [
        (sha256_text("both"), "several"),
        (sha256_text("near"), "albania"),
        (sha256_text("far"), "zimbabwe"),
    ]


def test_the_texts_of_a_region_are_in_the_order_of_their_keys():
    texts = [str(n) for n in range(50)]
    found = vector_files.homes(pl.LazyFrame({"text": texts, "region": ["austria"] * 50}))
    assert found["key"].to_list() == sorted(map(sha256_text, texts))


def test_the_vectors_follow_the_texts_whatever_the_order_they_are_read_in(tmp_path, capsys):
    out = tmp_path / "deep" / "embeddings"
    files = vector_files.write([_table("dxs"), _table(""), _table("bac")], TEXTS, "text_sha256", out)
    assert [path.name for path in files] == [f"train-0000{n}-of-00003.parquet" for n in range(3)]
    assert sorted(out.iterdir()) == files
    assert list(out.parent.iterdir()) == [out]  # what waited on the disk is gone
    assert pl.read_parquet(files, columns=["text_sha256", "region"]).rows() == TEXTS.rows()
    read = [themes.read_vectors(path) for path in files]
    assert np.concatenate([vectors for _, vectors in read]).tolist() == [VALUES[key] for key in TEXTS["key"]]
    assert "Z vector files written: started, 3 to do\n" in capsys.readouterr().out


def test_the_same_vectors_give_the_same_files(tmp_path):
    first = vector_files.write([_table("sabcd")], TEXTS, "text_sha256", tmp_path / "a")
    again = vector_files.write([_table("dc"), _table("bas")], TEXTS, "text_sha256", tmp_path / "b")
    assert [path.read_bytes() for path in first] == [path.read_bytes() for path in again]


def test_a_file_has_its_schema_its_model_and_groups_that_a_reader_can_skip(tmp_path, monkeypatch):
    monkeypatch.setattr(vector_files, "ROWS_PER_FILE", 9)
    monkeypatch.setattr(vector_files, "VECTOR_ROW_GROUP", 1)
    monkeypatch.setenv("CODE_COMMIT", "a" * 40)
    [path] = vector_files.write([_table("sabcd")], TEXTS, "text_sha256", tmp_path)
    file = pq.ParquetFile(path)
    assert file.schema_arrow.names == ["text_sha256", "region", "vector"]
    assert file.schema_arrow.field("vector").type == pa.list_(pa.float16(), 2)
    groups = [file.metadata.row_group(n).column(1).statistics for n in range(file.num_row_groups)]
    assert [(group.min, group.max) for group in groups] == [(region, region) for region in TEXTS["region"]]
    said = {"model": harrier.MODEL, "model_revision": harrier.REVISION, "code_commit": "a" * 40}
    assert said.items() <= read_provenance(file.schema_arrow.metadata).items()


def test_the_first_vector_of_a_text_is_kept(tmp_path):
    later = pa.table({"key": ["a", "b"], "vector": vector_column(np.full((2, 2), 7, np.float32))})
    [_, second, _] = vector_files.write([_table("sacd"), later], TEXTS, "text_sha256", tmp_path)
    assert themes.read_vectors(second)[1].tolist() == [[7, 7], VALUES["c"]]


def test_a_text_without_a_vector_is_an_error(tmp_path):
    with pytest.raises(RuntimeError, match=r"^2 of the 5 texts have no vector$"):
        vector_files.write([_table("sab")], TEXTS, "text_sha256", tmp_path / "out")
