"""Read what a release already has: the rows of its tables on the Hub, and the files that new rows join."""

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow.dataset as ds
from pampa_common import remote
from pampa_common.log import counted

from pampa_corpus import hub, rebuild_check
from pampa_corpus.build.release import REPO
from pampa_corpus.grow.add import file_of


def files_of(rev: hub.Revision, *folders: str) -> list[str]:
    """The files of ``folders`` in the release, in order."""
    return [path for path in sorted(hub.list_files(REPO, rev)) if path.startswith(folders)]


def read(rev: hub.Revision, folders: Sequence[str], columns: list[str], where: ds.Expression) -> pl.DataFrame:
    """The rows ``where`` of the tables in ``folders`` of the release."""
    files = files_of(rev, *folders)
    with ThreadPoolExecutor(rebuild_check.READERS) as pool:
        tables = pool.map(
            lambda path: remote.read_table(REPO, rev, path, columns=columns, where=where), files
        )
        return pl.concat(
            pl.DataFrame(table) for table in counted(tables, f"tables of {folders[0]} read", total=len(files))
        )


def _first_region(rev: hub.Revision, path: str) -> str:
    """The first region of one file of ``data/``, which is in order of region."""
    return str(pl.DataFrame(remote.read_table(REPO, rev, path, columns=["region"])).to_series().min())


def _joined(rows: pl.DataFrame, rev: hub.Revision, files: Sequence[str]) -> set[str]:
    """Which of ``files``, those of one source and language, ``rows`` join: none when there is no file."""
    firsts = [_first_region(rev, path) for path in files]
    return {files[file_of(region, firsts)] for region in rows["region"].unique()} if files else set()


def fetch_files_for(rows: pl.DataFrame, rev: hub.Revision, release: Path) -> None:
    """Download to ``release`` the files of ``data/`` that ``rows`` join (``grow.add``), and one at least."""
    data, wanted = files_of(rev, "data/"), set[str]()
    for some in rows.partition_by("source", "language"):
        folder = "/".join(("data", *some.select("source", "language").row(0), ""))
        wanted |= _joined(some, rev, [path for path in data if path.startswith(folder)])
    hub.snapshot(REPO, rev, release, sorted(wanted) or data[:1])
