"""Cross-table checks: the join helpers, the card lines and the report."""

from pathlib import Path

import polars as pl
import pytest

from pampa_common import crosscheck
from pampa_common.crosscheck import Check, differences, unsaid

LEFT = pl.LazyFrame({"id": ["a", "b", "c"], "x": [1, 2, None], "only_left": [0, 0, 0]})


ALL_FILES = ["README.md", "a/*", "caption_embeddings/*"]


def test_equal_tables_have_no_difference():
    right = pl.LazyFrame({"id": ["c", "a", "b"], "x": [None, 1, 2]})
    assert differences(LEFT, right, on="id").is_empty()


def test_a_value_that_differs_is_a_difference_with_both_values():
    right = pl.LazyFrame({"id": ["a", "b", "c"], "x": [1, 5, 7]})
    found = differences(LEFT, right, on="id").sort("id")
    assert found.to_dicts() == [
        {"id": "b", "x": 2, "x_there": 5, "found": "both"},
        {"id": "c", "x": None, "x_there": 7, "found": "both"},
    ]


def test_a_key_on_one_side_is_a_difference():
    right = pl.LazyFrame({"id": ["a", "b", "d"], "x": [1, 2, None]})
    found = differences(LEFT, right, on="id").sort("id")
    assert found.select("id", "found").rows() == [("c", "here"), ("d", "there")]


def test_a_subset_may_lack_keys_of_the_other_table():
    right = pl.LazyFrame({"id": ["a", "b", "c", "d"], "x": [1, 2, None, 4]})
    assert differences(LEFT, right, on="id", subset=True).is_empty()
    assert differences(right, LEFT, on="id", subset=True)["id"].to_list() == ["d"]


def test_tables_can_share_a_key_of_several_columns_and_nothing_else():
    left = pl.LazyFrame({"p": ["f", "f"], "i": ["1", "2"]})
    right = pl.LazyFrame({"p": ["f", "g"], "i": ["1", "2"]})
    found = differences(left, right, on=["p", "i"]).sort("p")
    assert found.rows() == [("f", "2", "here"), ("g", "2", "there")]


def test_a_key_repeated_on_one_side_is_a_difference():
    right = pl.LazyFrame({"id": ["a", "a", "b", "c"], "x": [1, 1, 2, None]})
    found = differences(LEFT, right, on="id")
    assert found["id"].to_list() == ["a"]
    assert found["found"].to_list() == ["repeated"]


@pytest.mark.parametrize("values", [[2, 1], [1, 2]])
def test_a_repeated_key_always_gives_its_smallest_values(values):
    left = pl.LazyFrame({"id": ["b", "b", "a"], "x": [*values, 0]})
    found = differences(left, pl.LazyFrame({"id": ["a", "b"], "x": [9, 9]}), on="id")
    assert found.select("id", "x").rows() == [("a", 0), ("b", 1)]


def test_a_key_repeated_with_two_values_is_one_difference():
    right = pl.LazyFrame({"id": ["a", "a", "b", "c"], "x": [1, 9, 2, None]})
    assert differences(LEFT, right, on="id")["id"].to_list() == ["a"]


def test_unsaid_gives_the_lines_of_the_data_the_card_lacks():
    assert unsaid("| a | 1 |\n| b | 2 |\n", "| a | 1 |\n| b | 3 |").to_dicts() == [
        {"the data gives": "| b | 3 |"}
    ]


def test_unsaid_finds_a_phrase_across_the_lines_of_a_paragraph():
    assert unsaid("the photos are in\n218,080 of these cells", "in 218,080 of").is_empty()
    assert unsaid("all is said", "all").schema == {"the data gives": pl.String}


def test_the_report_names_what_held_failed_and_was_skipped(tmp_path: Path, capsys):
    pl.DataFrame({"x": [1]}).write_parquet(tmp_path / "t.parquet")
    broken = pl.DataFrame({"row": list(range(5))})
    failed = crosscheck.run(
        tmp_path,
        [
            Check("one is one", ("t.parquet",), lambda _: broken.clear()),
            Check("no row is left", ("t.parquet",), lambda _: broken),
            Check("each text has a vector", ("t.parquet", "vectors/*.parquet"), lambda _: broken),
        ],
    )
    lines = [line.split(" ", 1)[1] for line in capsys.readouterr().out.splitlines()]
    assert failed == 1
    assert lines == [
        "one is one: started",
        "one is one: done in 0 s",
        "ok: one is one",
        "no row is left: started",
        "no row is left: done in 0 s",
        "FAILED: no row is left: 5 rows",
        "  {'row': 0}",
        "  {'row': 1}",
        "  {'row': 2}",
        "SKIPPED: each text has a vector: vectors/*.parquet is not in the folder",
        "1 held, 1 failed, 1 skipped",
    ]


def test_a_skipped_check_names_every_file_it_lacks(tmp_path: Path, capsys):
    crosscheck.run(tmp_path, [Check("all is there", ("a/*", "b/*"), lambda _: pl.DataFrame())])
    assert "a/*, b/* is not in the folder" in capsys.readouterr().out


def test_a_check_reads_the_folder_it_is_given(tmp_path: Path):
    seen: list[Path] = []

    def broken(folder: Path) -> pl.DataFrame:
        seen.append(folder)
        return pl.DataFrame()

    assert crosscheck.run(tmp_path, [Check("read", (), broken)]) == 0
    assert seen == [tmp_path]


@pytest.mark.parametrize(("embeddings", "files"), [(False, ["README.md", "a/*"]), (True, ALL_FILES)])
def test_a_release_is_downloaded_without_its_embeddings_unless_asked(tmp_path: Path, embeddings, files):
    asked: list[list[str]] = []
    checks = [
        Check("one", ("a/*", "README.md"), lambda _: pl.DataFrame()),
        Check("two", ("a/*", "caption_embeddings/*"), lambda _: pl.DataFrame()),
    ]
    crosscheck.crosscheck(tmp_path, checks, asked.append, embeddings=embeddings)
    assert asked == [files]


def test_a_release_that_breaks_a_promise_exits_with_status_1(tmp_path: Path):
    check = Check("no row is left", (), lambda _: pl.DataFrame({"row": [0]}))
    with pytest.raises(SystemExit) as stopped:
        crosscheck.crosscheck(tmp_path, [check, check], lambda _: None, embeddings=False)
    assert stopped.value.code == 1


def test_a_difference_shows_the_columns_that_the_tables_share():
    right = pl.LazyFrame({"id": ["a", "b", "c"], "x": [1, 2, 3], "only_right": [0, 0, 0]})
    found = differences(LEFT, right, on="id")
    assert found.to_dicts() == [{"id": "c", "x": None, "x_there": 3, "found": "both"}]


def test_equal_rows_and_the_extra_keys_of_a_larger_table_are_not_read(monkeypatch):
    here = pl.LazyFrame({"id": ["a", "b"], "x": [1, 2]})
    there = pl.LazyFrame({"id": ["a", "b", "c"], "x": [1, 5, 3]})
    odd = []
    real = crosscheck._odd_keys
    monkeypatch.setattr(
        crosscheck, "_odd_keys", lambda *args, **more: odd.append(real(*args, **more)) or odd[-1]
    )
    assert differences(here, there, on="id", subset=True)["id"].to_list() == ["b"]
    assert len(odd[0]) == 1
    differences(here, there, on="id")
    assert len(odd[1]) == 2


def test_a_hash_covers_the_key_and_the_shared_columns():
    table = pl.LazyFrame({"id": ["a", "a", "a"], "x": [1, 1, 2], "own": [1, 2, 3]})
    hashes = crosscheck._hashes(table, ["id"], ["x"])
    assert (hashes["key"].n_unique(), hashes["row"].is_duplicated().to_list()) == (1, [True, True, False])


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
    assert crosscheck.changed(_table(**noise), _table(), "key").is_empty()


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
        assert crosscheck.changed(*tables, "key").rows() == [("k", "different", columns)]


def test_a_small_number_is_compared_as_it_is():
    near, far = _table(lat=1e-9), _table(lat=1e-5)
    assert crosscheck.changed(near, _table(lat=0.0), "key").is_empty()
    assert crosscheck.changed(far, _table(lat=0.0), "key")["columns"].to_list() == [["lat"]]


def test_a_row_of_one_table_only_is_named():
    both = pl.concat([_table(), _table(key="rebuilt")]), pl.concat([_table(key="published"), _table()])
    assert crosscheck.changed(*both, "key").rows() == [
        ("published", "only published", None),
        ("rebuilt", "only rebuilt", None),
    ]
