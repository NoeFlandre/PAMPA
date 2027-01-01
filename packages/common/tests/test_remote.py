"""``pampa_common.remote.read_table`` against a Hub that fails."""

import io

import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from fake_hub import CUT, serve

from pampa_common import remote
from pampa_common.hub import Hub


@pytest.fixture
def path(monkeypatch):
    """A published table of three row groups of two rows, behind a Hub that fails once."""
    stream = io.BytesIO()
    table = pl.DataFrame({"region": ["a", "c", "a", "b", "c", "c"], "n": range(6), "text": list("uvwxyz")})
    pq.write_table(table.to_arrow(), stream, row_group_size=2)
    with serve(monkeypatch) as fake:
        fake.publish("me/d", {"data/0.parquet": stream.getvalue()})
        fake.fail("file", 503, CUT)
        yield "data/0.parquet"


@pytest.mark.parametrize(
    ("columns", "region", "rows"),
    [
        (["n"], None, [(n,) for n in range(6)]),
        (None, "a", [("a", 0, "u"), ("a", 2, "w")]),
        (["text", "n"], "b", [("x", 3)]),
        (["text", "n"], "bb", []),  # between two values of a row group, so its statistics do not exclude it
        (["n"], "z", []),
    ],
)
def test_a_table_is_read_by_columns_and_rows(path, columns, region, rows):
    where = None if region is None else ds.field("region") == region
    commit = Hub().revision("me/d")
    table = pl.DataFrame(remote.read_table("me/d", commit, path, columns=columns, where=where))
    assert table.columns == (columns or ["region", "n", "text"])
    assert table.rows() == rows


def test_the_rows_of_every_file_of_a_folder_are_read_in_order(monkeypatch):
    def file(region, n):
        pl.DataFrame({"region": region, "n": n}).write_parquet(stream := io.BytesIO())
        return stream.getvalue()

    files = {
        "data/1.parquet": file(["b", "a"], [3, 4]),
        "data/0.parquet": file(["a", "b"], [1, 2]),
        "data_other/0.parquet": file(["a"], [9]),
    }
    with serve(monkeypatch) as fake:
        fake.publish("me/d", files)
        commit = Hub().revision("me/d")
        rows = remote.read_folder("me/d", commit, "data", columns=["n"], where=ds.field("region") == "a")
    assert rows.to_dict(as_series=False) == {"n": [1, 4]}
