"""What ``rebuild_check.changed`` takes for a difference, and what ``hub.read_table`` reads."""

import io

import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from fake_hub import CUT, serve
from pampa_common import parquet

from pampa_corpus import hub, rebuild_check

LAT, AREA = 42.5, 3e12


def _table(**changed) -> pl.LazyFrame:
    """One row, with some of its columns ``changed``."""
    row = {"key": "k", "lat": LAT, "area_m2": AREA, "ids": ["way/1"], "name": None}
    types = {"lat": pl.Float64, "area_m2": pl.Float64, "name": pl.String}
    return pl.DataFrame([{**row, **changed}], schema_overrides=types).lazy()


@pytest.mark.parametrize(
    "noise",
    [
        {},
        {"lat": LAT + 1e-14},
        {"area_m2": AREA + 1e-2},  # the last digits of a large area
        {"lat": LAT + 6e-8},  # rounded to another number than LAT, and still close
        {"lat": LAT + 6e-8, "area_m2": AREA - 1e4},
    ],
)
def test_the_last_digits_of_a_number_are_not_a_difference(noise):
    assert rebuild_check.changed(_table(**noise), _table(), "key").is_empty()


@pytest.mark.parametrize(
    ("other", "columns"),
    [
        ({"lat": LAT + 1e-5}, ["lat"]),
        ({"lat": None}, ["lat"]),
        ({"area_m2": AREA * 1.00001}, ["area_m2"]),
        ({"name": "Park", "ids": ["way/1", "way/2"]}, ["ids", "name"]),
        ({"name": "Park", "lat": LAT + 6e-8}, ["name"]),
    ],
)
def test_the_columns_that_differ_are_named(other, columns):
    for tables in ((_table(**other), _table()), (_table(), _table(**other))):
        assert rebuild_check.changed(*tables, "key").rows() == [("k", "different", columns)]


def test_a_small_number_is_compared_as_it_is():
    near, far = _table(lat=1e-9), _table(lat=1e-5)
    assert rebuild_check.changed(near, _table(lat=0.0), "key").is_empty()
    assert rebuild_check.changed(far, _table(lat=0.0), "key")["columns"].to_list() == [["lat"]]


def test_a_row_of_one_table_only_is_named():
    both = pl.concat([_table(), _table(key="rebuilt")]), pl.concat([_table(key="published"), _table()])
    assert rebuild_check.changed(*both, "key").rows() == [
        ("published", "only published", None),
        ("rebuilt", "only rebuilt", None),
    ]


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
    table = pl.DataFrame(hub.read_table("me/d", hub.revision("me/d"), path, columns=columns, where=where))
    assert table.columns == (columns or ["region", "n", "text"])
    assert table.rows() == rows


def test_what_made_the_files_is_not_a_difference(tmp_path, monkeypatch):
    rows = pl.DataFrame({"polygon_id": ["way/1"], "region": ["andorra"], "geometry": [b"x"], "lat": [1.0]})
    path = "polygons/shapes/train-00000-of-00001.parquet"
    for side, commit in (("out", "0123abc"), ("release", "def5678")):
        monkeypatch.setenv("CODE_COMMIT", commit)
        parquet.save(tmp_path / side / path, rows)
    here, there = (tmp_path / side / path for side in ("out", "release"))
    assert here.read_bytes() != there.read_bytes()
    assert parquet.footer(here)["code_commit"] != parquet.footer(there)["code_commit"]
    assert rebuild_check.polygons_changed(tmp_path, ["andorra"]).is_empty()
