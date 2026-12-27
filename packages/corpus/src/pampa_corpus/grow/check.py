"""Split the stored texts of a region again, and compare the sentences with the published ones.

Nothing is uploaded. It shows that ``grow.split`` treats a new text as the published ones were treated: the
same sentences, languages and ids. A few rows differ for known reasons, so the check asks for a share of them
(``--at-least``):

- The published sentences were split in half precision on a graphics card, which rarely moves a cut.
- A web page fetched twice can have the sentences of one fetch in ``data/`` and the text of the other in
  ``texts/``.

The pages that v4.0 split by another rule (their ``sentences`` are empty, ADR 0005) are left out.
"""

import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow.dataset as ds
from pampa_common.log import counted, say
from pampa_common.marks import Mark, share

from pampa_corpus import hub, rebuild, rebuild_check
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import split
from pampa_corpus.translate.models import GlotLid

PAGE = ["url", "text", "sentences"]
SECTION = ["document_id", "project", "language", "revision_id", "section_index", "text"]
EXAMPLES = 10


def _read(
    rev: hub.Revision, folders: Sequence[str], columns: list[str], where: ds.Expression
) -> pl.DataFrame:
    """The rows ``where`` of the tables in ``folders`` of the release."""
    files = [path for path in sorted(hub.list_files(REPO, rev)) if path.startswith(tuple(folders))]
    with ThreadPoolExecutor(rebuild_check.READERS) as pool:
        tables = pool.map(lambda path: hub.read_table(REPO, rev, path, columns=columns, where=where), files)
        return pl.concat(
            pl.DataFrame(table) for table in counted(tables, f"tables of {folders[0]} read", total=len(files))
        )


def texts(
    rev: hub.Revision, rows: pl.DataFrame, documents: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The web pages and the sections of articles that ``rows`` come from."""
    urls = rows.filter(source="website")["url"].unique()
    pages = _read(rev, ["texts/website/pages/"], PAGE, ds.field("url").isin(urls.to_arrow()))
    ids = rebuild.permalinks(documents).join(rows, on="url", how="semi")["doc_key"].unique()
    folders = [f"texts/{project}/sections/" for project in rebuild.ARTICLES]
    sections = _read(rev, folders, SECTION, ds.field("document_id").isin(ids.to_arrow()))
    return pages.drop_nulls("sentences").unique("url", keep="first", maintain_order=True), sections


def check(revision: str, work: Path, region: str, at_least: float) -> Mark:
    """The share of the sentences of ``region`` that their texts give again, ``at_least`` this to pass."""
    release = work / "release"
    shutil.rmtree(release, ignore_errors=True)  # another region or release may have left its files there
    rev = hub.revision_of(REPO, revision)
    rebuild_check.fetch(rev, release, [region])
    rows = pl.read_parquet(release / rebuild_check.DATA, columns=split.COLUMNS)
    documents = pl.read_parquet(release / "texts/wiki*/documents/*.parquet")
    pages, sections = texts(rev, rows, documents)
    sat = split.Sat()
    made = pl.concat([split.pages(pages, sat, GlotLid()), split.articles(sections, sat)])
    published = rows.filter(
        pl.col("source").is_in(rebuild.ARTICLES) | pl.col("url").is_in(pages["url"].implode())
    )
    wrong = rebuild_check.changed(made.lazy(), published.lazy(), "id")
    for row in wrong.head(EXAMPLES).iter_rows(named=True):
        say(f"{row}")
    return Mark(
        f"sentences made again, of {published.height:,}",
        share(published.height - wrong.height, published.height),
        at_least,
    )
