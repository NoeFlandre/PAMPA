"""What ``rebuild_check.changed`` takes for a difference, and what ``hub.read_table`` reads."""

import io

import polars as pl
import pyarrow.dataset as ds
import pyarrow.parquet as pq
import pytest
from fake_hub import CUT, serve
from pampa_common import parquet

from pampa_corpus import facts, hub, rebuild_check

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


def test_a_check_starts_from_the_revision_asked_for_and_clean_folders(tmp_path, monkeypatch):
    calls = []
    for side in ("out", "release", "stage"):
        (tmp_path / side).mkdir()
        (tmp_path / side / "left").write_bytes(b"")  # by another check

    def build(pr, work, texts, release):
        calls.append(("build", pr, work, texts, release))
        assert sorted(path.name for path in work.iterdir()) == ["stage"]

    monkeypatch.setattr(rebuild_check.rebuild, "stage_all", lambda *given: calls.append(("stage", *given)))
    monkeypatch.setattr(rebuild_check.rebuild, "build", build)
    monkeypatch.setattr(rebuild_check.hub, "revision_of", lambda repo, ref: f"{repo} at {ref}")
    monkeypatch.setattr(rebuild_check, "fetch", lambda *given: calls.append(("fetch", *given)))
    monkeypatch.setattr(rebuild_check, "run", lambda work, checks: len(checks))
    failed = rebuild_check.check("v9", tmp_path, 3, regions=["a"], neighbours=["b"], carried=0)
    release = tmp_path / "release"
    assert failed == 3
    assert calls == [
        ("stage", tmp_path, 3, ["a", "b"]),
        ("fetch", f"{rebuild_check.REPO} at v9", release, ["a"]),
        ("build", 0, tmp_path, release, release),
    ]


def test_every_file_of_the_release_is_read_at_the_same_commit(tmp_path, monkeypatch, steps):
    read = []
    files = [
        "texts/wikipedia/documents/0.parquet",
        "data/website/eng_Latn/0.parquet",
        "texts/wikidata/facts/0.parquet",
        "README.md",
    ]

    def read_table(repo, rev, path, *, columns, where):
        read.append((rev, path, columns))
        return pl.DataFrame({"region": ["a"]}).to_arrow()

    monkeypatch.setattr(rebuild_check.hub, "snapshot", lambda repo, rev, *rest: read.append((rev, *rest)))
    monkeypatch.setattr(rebuild_check.hub, "list_files", lambda repo, rev: read.append((rev,)) or files)
    monkeypatch.setattr(rebuild_check.hub, "read_table", read_table)
    commit = hub.Revision("c0")
    rebuild_check.fetch(commit, tmp_path, ["a"])
    assert read == [
        (commit, tmp_path, ["texts/osm/*"]),
        (commit,),
        (commit, files[1], None),
        (commit, files[0], rebuild_check.DOCUMENTS),
        (commit, files[2], facts.READ),
    ]
    assert steps() == {"tables read: started, 1 to do", "tables of articles read: started, 1 to do"}
    read.clear()
    rebuild_check.fetch(commit, tmp_path, [])
    whole = [*rebuild_check.rebuild.TEXTS, "data/*", "polygons/shapes/*"]
    assert read == [(commit, tmp_path, whole)]


def test_the_checks_say_what_must_hold():
    assert [check.promise for check in rebuild_check.checks([], 0)] == [
        "every text of the sentences finds its polygons in the raw extracts",
        "the rebuilt polygons are the published ones",
        "the rebuilt sentences are the published ones",
    ]
