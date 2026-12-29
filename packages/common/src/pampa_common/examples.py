"""Run the code examples of the pages a reader of PAMPA meets (``pampa_common.pages``), and name what fails.

The Python and SQL examples run as they are written, except that they read little, so that a check of a table
of 92 GB takes seconds:

- ``load_dataset`` streams, and the first row of each dataset that an example makes is read;
- ``snapshot_download`` lists the files it would download, and fails if there are none;
- ``scan_parquet`` of Polars reads the first ``SCANNED`` rows, so a filter or a join may find nothing;
- DuckDB plans an SQL query, which reads its tables' columns and no row.

The examples of one page run in order and share their names, as a reader who follows the page has them. An
example that fails is tried twice more, in case the Hub was slow or busy.

The report is Markdown, for the summary of the Readers workflow. Usage, which exits 1 on a failed example:
``python -m pampa_common.examples ROOT``, where ``ROOT`` is the PAMPA repository.
"""

import re
import sys
from collections.abc import Callable, Generator
from contextlib import contextmanager
from itertools import chain
from pathlib import Path
from typing import Any
from unittest.mock import patch

import datasets
import duckdb
import huggingface_hub
import polars as pl

from pampa_common import pages, retry
from pampa_common.pages import Page

SCANNED = 10_000
_EXAMPLE = re.compile(r"^```(python|sql)\n(.*?)^```", re.MULTILINE | re.DOTALL)


@contextmanager
def light() -> Generator[None]:
    """Make ``load_dataset`` stream, ``scan_parquet`` stop early and ``snapshot_download`` only list files."""
    load, download, scan = datasets.load_dataset, huggingface_hub.snapshot_download, pl.scan_parquet

    def stream(*args: Any, **options: Any) -> Any:  # noqa: ANN401 (the arguments and result of load_dataset)
        return load(*args, **options | {"streaming": True})

    def listed(*args: Any, **options: Any) -> None:  # noqa: ANN401 (the arguments of snapshot_download)
        if not download(*args, **options, dry_run=True):
            raise ValueError("snapshot_download finds no file")

    def started(*args: Any, **options: Any) -> pl.LazyFrame:  # noqa: ANN401 (the arguments of scan_parquet)
        options["n_rows"] = SCANNED
        return scan(*args, **options)

    with (
        patch.object(datasets, "load_dataset", stream),
        patch.object(pl, "scan_parquet", started),
        patch.object(huggingface_hub, "snapshot_download", listed),
    ):
        yield


def run(language: str, code: str, names: dict[str, Any]) -> None:
    """Run one example; ``names`` holds the page's names so far, and gains those the example makes."""
    if language == "sql":
        duckdb.sql(f"EXPLAIN {code}")
        return
    before = dict(names)
    exec(code, names)  # noqa: S102 (the examples of our own pages)
    for name, value in names.items():
        if isinstance(value, datasets.IterableDataset) and value is not before.get(name):
            _first(name, value)


def _first(name: str, rows: datasets.IterableDataset) -> None:
    if next(iter(rows), None) is None:
        raise ValueError(f"{name} has no row")


def failures(page: Page, runner: Callable[[str, str, dict[str, Any]], None] = run) -> tuple[list[str], int]:
    """The examples of ``page`` that fail, as lines of the report, and how many examples it has."""
    examples = _EXAMPLE.findall(page.text)
    names: dict[str, Any] = {}
    found = []
    for number, (language, code) in enumerate(examples, start=1):
        title = f"{page.url}, {language} example {number} of {len(examples)}"
        sys.stderr.write(f"{title}\n")  # the last one named is the one that hangs, if the job is stopped
        error = _failure(lambda language=language, code=code: runner(language, code, names))
        if error is not None:
            found.append(f"- {title}: {type(error).__name__}: {' '.join(str(error).split())}")
    return found, len(examples)


def _failure(example: Callable[[], None]) -> Exception | None:
    """What makes ``example`` fail three times, a minute then two apart; None if it runs."""

    def tried() -> None:
        try:
            example()
        except pl.exceptions.PanicException as error:  # not an Exception, so it would end the whole check
            raise RuntimeError(f"Polars crashed: {error}") from error

    try:
        retry.retry(tried, attempts=3, first_s=60, again=lambda _: True)
    except Exception as error:  # noqa: BLE001 (an example can fail in any way, and the next ones still run)
        return error
    return None


def main(argv: list[str]) -> int:
    """Entry point: ``python -m pampa_common.examples ROOT``."""
    failed, total = [], 0
    with light():
        for page in chain.from_iterable(source.pages for source in pages.sources(Path(argv[0]))):
            lines, count = failures(page)
            failed += lines
            total += count
    print("\n".join([f"## Examples: {len(failed)} failed of {total}", "", *failed]))  # noqa: T201
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
