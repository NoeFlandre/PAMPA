"""The texts of ``data/`` that are not about the place they are linked to.

An address that its owner gave up often shows something else on the day it is read: online gambling, a domain
for sale, an empty server. ``PAGES`` lists these web pages with what they show. The list was made once, on the
pages of v5.4, from words of many languages and then by reading the doubtful pages. Its folder on the Hub says
how, and what it misses.

Nothing is removed. A reader keeps the rows whose ``text_issue`` is null.
"""

from pathlib import Path

import polars as pl
from pampa_common.log import counted

from pampa_corpus.build import write
from pampa_corpus.label import attach

COLUMN = "text_issue"  # the last column of ``data/``
PAGES = "texts/website/suspect_pages/train-00000-of-00001.parquet"


def _issues(source: str, rows: pl.DataFrame, pages: pl.DataFrame) -> pl.Series:
    """The issue of each of ``rows`` of ``source``, in their order: for a web page, the one of ``pages``."""
    if source == "website":
        return rows.join(pages, on="url", how="left", maintain_order="left")[COLUMN]
    return pl.Series(COLUMN, [None] * rows.height, dtype=pl.String)


def issue_column(release: Path) -> list[Path]:
    """Write beside each sentence of ``release`` the issue of its text, null when it has none.

    Every other column stays as it was. Raises ``ValueError`` when ``PAGES`` lists a page twice, before any
    file changes. Returns the files, all rewritten.
    """
    pages = pl.read_parquet(release / PAGES, columns=["url", COLUMN])
    if pages["url"].is_duplicated().any():
        raise ValueError(f"{PAGES} lists a page twice")
    files = attach.data_files(release)
    for file in counted(files, "files given their text issues"):
        source = file.relative_to(release / "data").parts[0]
        issue = _issues(source, pl.read_parquet(file, columns=["url"]), pages)
        write.with_last_columns(file, issue.to_frame())
    return files
