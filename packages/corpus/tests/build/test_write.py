import json

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import shapely
from pampa_common.layout import provenance, read_provenance

from pampa_corpus.build.write import write_stream, write_table

SQUARE = shapely.box(0, 0, 1, 1)
POLYGON = shapely.to_wkb(SQUARE)
MULTIPOLYGON = shapely.to_wkb(shapely.MultiPolygon([SQUARE, shapely.box(2, 0, 3, 1)]))


def write_shards(df: pl.DataFrame, out, **options):
    return write_stream([df], df.height, out, **options)


def test_shards_names_counts_and_order(tmp_path):
    df = pl.DataFrame({"x": list(range(10))})
    out = tmp_path / "data" / "wikipedia"
    paths = write_shards(df, out, rows_per_shard=4, row_group_size=2)
    assert [p.name for p in paths] == [
        "train-00000-of-00003.parquet",
        "train-00001-of-00003.parquet",
        "train-00002-of-00003.parquet",
    ]
    assert pl.read_parquet(out).equals(df)
    meta = pq.ParquetFile(paths[0]).metadata
    assert meta.num_row_groups == 2
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert meta.row_group(0).column(0).statistics.has_min_max
    assert meta.row_group(0).column(0).has_offset_index  # the Hub viewer reads one page, not a whole group


def test_rewrite_replaces_previous_shards(tmp_path):
    out = tmp_path / "d"
    write_shards(pl.DataFrame({"x": list(range(10))}), out, rows_per_shard=4)
    write_shards(pl.DataFrame({"x": [1]}), out, rows_per_shard=4)
    assert [p.name for p in out.iterdir()] == ["train-00000-of-00001.parquet"]


def test_empty_frame_writes_nothing(tmp_path):
    assert write_shards(pl.DataFrame({"x": []}), tmp_path / "d", rows_per_shard=4) == []
    assert not (tmp_path / "d").exists()


def test_geoparquet_metadata(tmp_path):
    df = pl.DataFrame({"geometry": [MULTIPOLYGON]})
    [path] = write_shards(df, tmp_path / "p", rows_per_shard=4, geometry="geometry")
    geo = json.loads(pq.read_schema(path).metadata[b"geo"])
    assert geo["primary_column"] == "geometry"
    assert geo["columns"]["geometry"]["encoding"] == "WKB"
    assert geo["version"] == "1.1.0"


def test_geometry_polygons_are_written_as_one_part_multipolygons(tmp_path):
    df = pl.DataFrame({"geometry": [POLYGON, MULTIPOLYGON, None]}, schema={"geometry": pl.Binary})
    [path] = write_shards(df, tmp_path / "p", rows_per_shard=4, geometry="geometry")
    polygon, multipolygon, missing = pl.read_parquet(path)["geometry"].to_list()
    assert shapely.from_wkb(polygon).equals_exact(shapely.MultiPolygon([SQUARE]), 0)
    assert multipolygon == MULTIPOLYGON  # already a MultiPolygon: the very same bytes
    assert missing is None


def test_geometry_refuses_a_shape_that_is_not_polygonal(tmp_path):
    df = pl.DataFrame({"geometry": [MULTIPOLYGON, shapely.to_wkb(shapely.Point(0, 0))]})
    with pytest.raises(ValueError, match=r"^geometry: 1 shape\(s\) neither Polygon nor MultiPolygon$"):
        write_shards(df, tmp_path / "p", rows_per_shard=4, geometry="geometry")


def test_no_geo_metadata_by_default(tmp_path):
    [path] = write_shards(pl.DataFrame({"x": [1]}), tmp_path / "p", rows_per_shard=4)
    assert b"geo" not in (pq.read_schema(path).metadata or {})


def test_stream_fills_shards_across_frame_boundaries(tmp_path):
    frames = [pl.DataFrame({"x": [0, 1, 2]}), pl.DataFrame({"x": [3]}), pl.DataFrame({"x": [4, 5, 6, 7, 8]})]
    paths = write_stream(frames, 9, tmp_path / "d", rows_per_shard=4, row_group_size=2)
    assert [pl.read_parquet(p)["x"].to_list() for p in paths] == [[0, 1, 2, 3], [4, 5, 6, 7], [8]]
    assert paths[-1].name == "train-00002-of-00003.parquet"


def test_stream_keeps_geo_metadata_on_every_shard(tmp_path):
    frames = [pl.DataFrame({"geometry": [MULTIPOLYGON, MULTIPOLYGON, MULTIPOLYGON]})]
    paths = write_stream(frames, 3, tmp_path / "p", rows_per_shard=2, geometry="geometry")
    assert all(b"geo" in pq.read_schema(p).metadata for p in paths)


def test_stream_tops_up_a_partly_filled_shard_from_a_larger_frame(tmp_path):
    frames = [pl.DataFrame({"x": [0, 1, 2]}), pl.DataFrame({"x": [3, 4, 5, 6, 7]})]
    paths = write_stream(frames, 8, tmp_path / "d", rows_per_shard=4)
    assert [pl.read_parquet(p)["x"].to_list() for p in paths] == [[0, 1, 2, 3], [4, 5, 6, 7]]


def test_geo_metadata_is_exactly_geoparquet_1_1(tmp_path):
    [path] = write_shards(pl.DataFrame({"g": [MULTIPOLYGON]}), tmp_path / "p", rows_per_shard=4, geometry="g")
    assert json.loads(pq.read_schema(path).metadata[b"geo"]) == {
        "version": "1.1.0",
        "primary_column": "g",
        "columns": {"g": {"encoding": "WKB", "geometry_types": ["MultiPolygon"]}},
    }


def test_stream_puts_the_provenance_in_every_shard_footer_beside_geo(tmp_path):
    footer = provenance(model="org/model", model_revision="abc1234", code_commit="0123abc")
    frames = [pl.DataFrame({"geometry": [MULTIPOLYGON, MULTIPOLYGON, MULTIPOLYGON]})]
    paths = write_stream(frames, 3, tmp_path / "p", rows_per_shard=2, geometry="geometry", metadata=footer)
    for path in paths:
        metadata = pq.read_schema(path).metadata
        assert b"geo" in metadata
        said = read_provenance(metadata)
        assert said.keys() == {"model", "model_revision", "code_commit", "command", "inputs"}
        assert (said["model"], said["model_revision"], said["code_commit"]) == (
            "org/model",
            "abc1234",
            "0123abc",
        )


def test_write_table_caps_row_groups_and_keeps_the_footer(tmp_path):
    table = pa.table({"x": list(range(5))}).replace_schema_metadata({b"model": b"m"})
    path = write_table(table, tmp_path / "deep" / "t.parquet", row_group_size=2)
    meta = pq.ParquetFile(path).metadata
    assert [meta.row_group(i).num_rows for i in range(meta.num_row_groups)] == [2, 2, 1]
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert meta.row_group(0).column(0).has_offset_index
    assert pq.read_table(path).equals(table)
    assert pq.read_schema(path).metadata[b"model"] == b"m"


def test_no_rows_leaves_no_shards_of_an_earlier_run(tmp_path):
    out = tmp_path / "d"
    write_shards(pl.DataFrame({"x": [1, 2]}), out, rows_per_shard=4)
    assert write_stream([], 0, out, rows_per_shard=4) == []
    assert not out.exists()


@pytest.mark.parametrize("total", [2, 5, 9])
def test_a_wrong_row_count_is_refused_and_keeps_the_earlier_shards(tmp_path, total):
    out = tmp_path / "d"
    write_shards(pl.DataFrame({"x": [0]}), out, rows_per_shard=4)
    with pytest.raises(ValueError, match=f"expected {total} rows, got 3"):
        write_stream([pl.DataFrame({"x": [1, 2, 3]})], total, out, rows_per_shard=4)
    assert pl.read_parquet(out)["x"].to_list() == [0]
    assert [path.name for path in tmp_path.iterdir()] == ["d"]  # no half-written folder beside it


def test_the_row_groups_of_a_shard_do_not_depend_on_the_frames_the_rows_come_in(tmp_path):
    rows = pl.DataFrame({"x": list(range(11))})
    pieces = [rows.head(1), rows.slice(1, 1), rows.slice(2, 6), rows.slice(8, 0), rows.slice(8)]
    whole = write_shards(rows, tmp_path / "whole", rows_per_shard=6, row_group_size=2)
    parts = write_stream(iter(pieces), 11, tmp_path / "parts", rows_per_shard=6, row_group_size=2)
    assert [path.read_bytes() for path in parts] == [path.read_bytes() for path in whole]
