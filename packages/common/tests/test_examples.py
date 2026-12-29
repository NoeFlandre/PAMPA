from pathlib import Path
from types import SimpleNamespace

import datasets
import duckdb
import huggingface_hub
import polars as pl
import pytest

from pampa_common import examples as module
from pampa_common import retry
from pampa_common.examples import failures, light, main, run
from pampa_common.pages import Page

CARD = """Text
```python
one = 1
```
```bash
make everything
```
```sql
SELECT 1
```
```python
two = one + 1
```
"""


@pytest.fixture(autouse=True)
def waits(monkeypatch) -> list[float]:
    """The waits between tries, noted and not slept."""
    noted: list[float] = []
    monkeypatch.setattr(retry, "time", SimpleNamespace(sleep=noted.append))
    return noted


def rows(count: int) -> datasets.IterableDataset:
    three = datasets.Dataset.from_dict({"id": [0, 1, 2]}).to_iterable_dataset()
    return three.filter(lambda row: row["id"] < count)


def test_light_streams_datasets_and_only_lists_a_snapshot(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(datasets, "load_dataset", lambda *a, **k: calls.append((a, k)) or "rows")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append((a, k)) or ["a"])
    kept = datasets.load_dataset
    with light():
        assert datasets.load_dataset("me/data", "all", split="train", streaming=False) == "rows"
        huggingface_hub.snapshot_download("me/data", revision="v1")
    assert calls == [
        (("me/data", "all"), {"split": "train", "streaming": True}),
        (("me/data",), {"revision": "v1", "dry_run": True}),
    ]
    assert datasets.load_dataset is kept


def test_light_refuses_a_snapshot_of_no_file(monkeypatch) -> None:
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *_, **__: [])
    with light(), pytest.raises(ValueError, match=r"^snapshot_download finds no file$"):
        huggingface_hub.snapshot_download("me/data", allow_patterns=["gone-*"])


def test_light_reads_only_the_first_rows_of_a_polars_scan(tmp_path) -> None:
    file = tmp_path / "rows.parquet"
    pl.DataFrame({"id": range(module.SCANNED + 1)}).write_parquet(file)
    kept = pl.scan_parquet
    with light():
        names: dict[str, pl.DataFrame] = {}
        run("python", f"import polars as pl\nrows = pl.scan_parquet({str(file)!r}).collect()", names)
        assert names["rows"].height == module.SCANNED
    assert pl.scan_parquet is kept


def test_run_reads_the_first_row_of_each_dataset_an_example_makes() -> None:
    names = {"rows": rows}
    run("python", "some = rows(2)", names)
    assert "some" in names
    with pytest.raises(ValueError, match=r"^none has no row$"):
        run("python", "none = rows(0)", names)
    run("python", "other = 1", names)  # `none` came from an earlier example, and was judged there


def test_run_reads_a_dataset_that_takes_the_name_of_an_earlier_one() -> None:
    with pytest.raises(ValueError, match=r"^some has no row$"):
        run("python", "some = some.filter(lambda row: row['id'] > 5)", {"some": rows(2)})


def test_run_plans_sql_without_running_it() -> None:
    run("sql", "SELECT error('it ran') FROM range(3)", {})
    with pytest.raises(duckdb.BinderException):
        run("sql", "SELECT gone FROM range(3)", {})


def test_the_examples_of_a_page_run_in_order_and_share_names(capsys) -> None:
    ran = []

    def runner(language: str, code: str, names: dict[str, object]) -> None:
        ran.append((language, code, dict(names)))
        names[code] = True

    assert failures(Page("https://a.org", CARD), runner) == ([], 3)
    assert ran == [
        ("python", "one = 1\n", {}),
        ("sql", "SELECT 1\n", {"one = 1\n": True}),
        ("python", "two = one + 1\n", {"one = 1\n": True, "SELECT 1\n": True}),
    ]
    assert capsys.readouterr().err.splitlines() == [
        "https://a.org, python example 1 of 3",
        "https://a.org, sql example 2 of 3",
        "https://a.org, python example 3 of 3",
    ]


def test_a_failed_example_is_tried_again_then_named_and_the_next_ones_run(waits: list[float]) -> None:
    page = Page(
        "https://a.org", "```python\n1 / 0\n```\n```python\nraise KeyError('a\\nb')\n```\n```python\n1\n```\n"
    )
    assert failures(page) == (
        [
            "- https://a.org, python example 1 of 3: ZeroDivisionError: division by zero",
            "- https://a.org, python example 2 of 3: KeyError: 'a\\nb'",
        ],
        3,
    )
    assert waits == [60, 120, 60, 120]


def test_a_crash_of_polars_is_reported_and_the_next_examples_run() -> None:
    def runner(_language: str, code: str, _names: dict[str, object]) -> None:
        if code == "1\n":
            raise pl.exceptions.PanicException("no path")

    page = Page("https://a.org", "```python\n1\n```\n```python\n2\n```\n")
    line = "- https://a.org, python example 1 of 2: RuntimeError: Polars crashed: no path"
    assert failures(page, runner) == ([line], 2)


def test_a_failure_that_ends_is_not_reported() -> None:
    replies = iter([OSError("busy"), None])

    def runner(*_) -> None:
        reply = next(replies)
        if reply:
            raise reply

    assert failures(Page("https://a.org", "```python\n1\n```\n"), runner) == ([], 1)


def test_an_error_of_several_lines_is_reported_on_one() -> None:
    def runner(*_) -> None:
        raise ValueError("no config\n  pick one")

    lines, _ = failures(Page("https://a.org", "```sql\n1\n```\n"), runner)
    assert lines == ["- https://a.org, sql example 1 of 1: ValueError: no config pick one"]


def test_main_reports_every_page_and_fails_on_a_failed_example(monkeypatch, capsys) -> None:
    source = SimpleNamespace(pages=["good", "bad"])
    monkeypatch.setattr(module.pages, "sources", lambda root: [source] * (2 if root == Path("here") else 0))
    monkeypatch.setattr(module, "failures", lambda page: (["- bad"] if page == "bad" else [], 2))
    assert main(["here"]) == 1
    assert capsys.readouterr().out == "## Examples: 2 failed of 8\n\n- bad\n- bad\n"
    source.pages = ["good"]
    assert main(["here"]) == 0
    assert capsys.readouterr().out == "## Examples: 0 failed of 4\n\n"
