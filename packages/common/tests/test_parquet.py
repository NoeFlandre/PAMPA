"""``pampa_common.parquet``: a table is written whole, and says what made it."""

import json

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from killed import check_restart
from polars.testing import assert_frame_equal

from pampa_common import made_by, parquet

ROWS = pl.DataFrame({"x": [1, 2, 3], "y": ["a", None, "c"]})
KINDS = {"frame": ROWS, "query": ROWS.lazy(), "arrow": ROWS.to_arrow()}


@pytest.fixture(autouse=True)
def now(monkeypatch):
    """The record of this process, with one input."""
    monkeypatch.setenv("CODE_COMMIT", "0123abc")
    monkeypatch.setattr(made_by.sys, "argv", ["/bin/pampa-test", "run"])
    made_by.forget()
    made_by.note("me/data", "f" * 40)
    yield {
        "code_commit": "0123abc",
        "command": "pampa-test run",
        "inputs": json.dumps([f"me/data@{'f' * 40}"]),
    }
    made_by.forget()


@pytest.mark.parametrize("kind", KINDS)
def test_every_kind_of_table_says_what_made_it(tmp_path, now, kind):
    path = tmp_path / "deep" / "t.parquet"
    assert parquet.save(path, KINDS[kind], facts={"model": "m"}, compression="zstd", row_group_size=2) == path
    assert parquet.footer(path) == {"model": "m", **now}
    assert_frame_equal(pl.read_parquet(path), ROWS)
    meta = pq.ParquetFile(path).metadata
    assert meta.num_row_groups == 2
    assert meta.row_group(0).column(0).compression == "ZSTD"
    assert [p.name for p in path.parent.iterdir()] == ["t.parquet"]
    parquet.save(path, KINDS[kind])
    assert parquet.footer(path) == now


def test_an_arrow_table_brings_its_own_facts_and_the_given_ones_win(tmp_path, now):
    table = ROWS.to_arrow().replace_schema_metadata({"model": "old", "kept": "yes"})
    parquet.save(tmp_path / "t.parquet", table, facts={"model": "new"})
    assert parquet.footer(tmp_path / "t.parquet") == {"model": "new", "kept": "yes", **now}
    assert table.schema.metadata == {b"model": b"old", b"kept": b"yes"}


def test_a_table_in_memory_has_the_same_footer(now):
    data = parquet.to_bytes(ROWS, facts={"model": "m"})
    assert parquet.footer(data) == {"model": "m", **now}
    assert parquet.footer(parquet.to_bytes(ROWS)) == now
    assert_frame_equal(pl.read_parquet(data), ROWS)


def test_a_table_in_several_parts_appears_at_the_end(tmp_path, now):
    path, part = tmp_path / "deep" / "t.parquet", ROWS.to_arrow().replace_schema_metadata({"model": "m"})
    with parquet.writer(path, part.schema, compression="zstd") as file:
        file.write_table(part)
        file.write_table(part)
        assert not path.exists()
    assert parquet.footer(path) == {"model": "m", **now}
    assert_frame_equal(pl.read_parquet(path), pl.concat([ROWS, ROWS]))
    assert pq.ParquetFile(path).metadata.row_group(0).column(0).compression == "ZSTD"
    with pytest.raises(KeyboardInterrupt), parquet.writer(path, pa.schema({"z": pa.int8()})):
        raise KeyboardInterrupt
    assert pl.read_parquet(path).columns == ["x", "y"]
    assert [p.name for p in path.parent.iterdir()] == ["t.parquet"]


def test_a_step_takes_over_the_inputs_of_the_files_it_reads(tmp_path):
    parquet.save(tmp_path / "new" / "folders" / "a.parquet", ROWS)
    ROWS.write_parquet(tmp_path / "plain.parquet")
    made_by.forget()
    parquet.reads([tmp_path / "new" / "folders" / "a.parquet", tmp_path / "plain.parquet"])
    assert made_by.inputs() == [f"me/data@{'f' * 40}"]


STEP = """
import polars as pl
import pyarrow.parquet as pq
from pampa_common import parquet
rows = pl.DataFrame({"x": range(1000)})
parquet.save(folder / "frame.parquet", rows)
parquet.save(folder / "query.parquet", rows.lazy())
parquet.save(folder / "arrow.parquet", rows.to_arrow())
with parquet.writer(folder / "parts.parquet", rows.to_arrow().schema) as file:
    file.write_table(rows.to_arrow())
"""


def test_a_step_killed_in_the_middle_of_any_file_starts_again(tmp_path):
    assert check_restart(STEP, tmp_path) == 4


def test_the_check_sees_a_step_that_trusts_half_a_file(tmp_path):
    step = """
import polars as pl
if not (folder / "a.parquet").exists():
    pl.DataFrame({"x": range(1000)}).write_parquet(folder / "a.parquet")
"""
    with pytest.raises(pl.exceptions.ComputeError):
        check_restart(step, tmp_path)
