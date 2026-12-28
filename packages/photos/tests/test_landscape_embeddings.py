import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from fakes import FakeHub

from pampa_photos.embed import landscape_embeddings as le
from pampa_photos.embed.images import DIM
from pampa_photos.layout import LANDSCAPE


def _source(ids, values) -> pa.Table:
    """A source file as the source dataset stores it: int64 photo ids, float16 embeddings, not normalised."""
    vectors = np.array([np.full(DIM, v) for v in values], dtype=np.float16)
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float16()), DIM)
    return pa.table({"photo_id": pa.array(ids, pa.int64()), "vector": embedding})


def _index(rows) -> pl.DataFrame:
    """Index rows (platform, photo_id, status, shard)."""
    return pl.DataFrame(rows, schema=["platform", "photo_id", "status", "shard"], orient="row")


def _files(tmp_path, tables: dict[str, pa.Table]):
    """Source files written under tmp_path/source, and the open_file that reads them."""
    folder = tmp_path / "source"
    folder.mkdir()
    for name, table in tables.items():
        pq.write_table(table, folder / name)
    opened: list[str] = []

    def open_file(path: str):
        opened.append(path)
        return (folder / path).open("rb")

    return open_file, opened


def test_float_rows_returns_the_requested_rows_in_their_order_as_float32():
    vectors = pa.array(np.arange(3 * 4, dtype=np.float16), pa.float16())
    column = pa.chunked_array([pa.FixedSizeListArray.from_arrays(vectors, 4)])
    rows = le.float_rows(column, [2, 0], 4)
    assert rows.dtype == np.float32
    assert rows.tolist() == [[8.0, 9.0, 10.0, 11.0], [0.0, 1.0, 2.0, 3.0]]
    assert le.float_rows(column, [], 4).shape == (0, 4)


def test_stored_photos_keeps_the_stored_inaturalist_photos_with_their_shard():
    index = _index(
        [
            (LANDSCAPE, "5", "ok", "inaturalist/shard-00001.parquet"),
            (LANDSCAPE, "6", "http_404", None),
            (LANDSCAPE, "7", "not_attempted", None),
            ("flickr", "8", "ok", "flickr/shard-00000.parquet"),
        ]
    )
    assert le.stored_photos(index) == {5: "inaturalist/shard-00001.parquet"}


def test_copy_source_file_takes_each_wanted_photo_once_and_normalises_it():
    remaining = {5, 9}
    ids, vectors = le.copy_source_file(_source([5, 9, 5, 4], [1.0, 2.0, 3.0, 4.0]), remaining)
    assert ids == [5, 9]
    assert remaining == set()
    assert np.allclose(np.linalg.norm(vectors.astype(np.float32), axis=1), 1.0, atol=1e-3)
    assert np.allclose(vectors[0], 1 / np.sqrt(DIM), atol=1e-3)


def test_copy_source_file_with_nothing_wanted_returns_no_rows():
    ids, vectors = le.copy_source_file(_source([1], [1.0]), {2})
    assert ids == []
    assert vectors.shape == (0, DIM)


def test_copy_files_reads_files_in_order_skips_the_useless_ones_and_stops_once_all_are_copied(tmp_path):
    open_file, opened = _files(
        tmp_path,
        {
            "a.parquet": _source([9], [9.0]),
            "b.parquet": _source([1, 2], [1.0, 2.0]),
            "c.parquet": _source([3], [3.0]),
            "d.parquet": _source([4], [4.0]),
        },
    )
    ids, vectors = le.copy_files(["a.parquet", "b.parquet", "c.parquet", "d.parquet"], open_file, {1, 2, 3})
    assert ids == [1, 2, 3]
    assert vectors.shape == (3, DIM)
    assert opened == ["a.parquet", "b.parquet", "b.parquet", "c.parquet", "c.parquet"]


def test_embedding_table_has_the_pack_schema_and_the_shard_of_each_photo():
    vectors = np.ones((2, DIM), dtype=np.float16)
    table = le.embedding_table(
        [5, 9], vectors, {5: "inaturalist/shard-00001.parquet", 9: "x/shard-00002.parquet"}
    )
    assert table.schema == le.PACK_SCHEMA
    assert table["photo_id"].to_pylist() == ["5", "9"]
    assert table["platform"].to_pylist() == [LANDSCAPE, LANDSCAPE]
    assert table["shard"].to_pylist() == ["inaturalist/shard-00001.parquet", "x/shard-00002.parquet"]


def test_run_replaces_every_file_of_the_folder_with_packs_of_the_stored_photos(
    tmp_path, hub_root, monkeypatch, steps
):
    monkeypatch.setattr(le, "PACK_ROWS", 2)
    old = tmp_path / "old.parquet"
    pq.write_table(_source([1], [1.0]), old)
    api = FakeHub(hub_root, {"embeddings/inaturalist/part-00000.parquet": old})
    open_file, _ = _files(tmp_path, {"s.parquet": _source([1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0])})
    shard_of = {
        1: "inaturalist/shard-00000.parquet",
        2: "inaturalist/shard-00000.parquet",
        3: "inaturalist/shard-00001.parquet",
    }
    assert le.run(api, shard_of, ["s.parquet"], open_file=open_file, work=tmp_path / "work") == 3
    assert sorted(path for path, _ in api.uploads) == [
        "embeddings/inaturalist/shards-00000-00000.parquet",
        "embeddings/inaturalist/shards-00001-00001.parquet",
    ]
    assert api.deletes == ["embeddings/inaturalist/part-00000.parquet"]
    first = pq.read_table(hub_root / "embeddings/inaturalist/shards-00000-00000.parquet")
    assert first.schema == le.PACK_SCHEMA
    assert first["photo_id"].to_pylist() == ["1", "2"]
    assert "packs written: started" in steps()
