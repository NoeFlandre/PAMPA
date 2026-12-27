"""Split the stored texts of a region again, add documents again, and compare both with the published rows.

Nothing is uploaded. The first part shows that ``grow.split`` treats a new text as the published ones were
treated: the same sentences, languages and ids. A few rows differ for known reasons, so the check asks for a
share of them (``--at-least``):

- The published sentences were split in half precision on a graphics card, which rarely moves a cut.
- A web page fetched twice can have the sentences of one fetch in ``data/`` and the text of the other in
  ``texts/``.

The pages that v4.0 split by another rule (their ``sentences`` are empty, ADR 0005) are left out.

The second part takes half of the documents out of a copy of ``data/`` and adds them again (``grow.add``).
Every row must be as published, but for what the models gave the documents that were taken out.
"""

import shutil
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import polars as pl
import pyarrow.dataset as ds
from pampa_common import parquet
from pampa_common.log import counted, say, stage
from pampa_common.marks import Mark, share

from pampa_corpus import hub, rebuild, rebuild_check
from pampa_corpus.build.assemble import META_COLUMNS
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import add, split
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


def _told(what: str, wrong: pl.DataFrame, total: int, at_least: float) -> Mark:
    """The share of ``total`` rows that are not among the ``wrong`` ones, some of which it names."""
    for row in wrong.head(EXAMPLES).iter_rows(named=True):
        say(f"{row}")
    return Mark(f"{what}, of {total:,}", share(total - wrong.height, total), at_least)


@stage("half of the documents taken out and added again")
def added_again(release: Path, work: Path) -> Mark:
    """The share of the rows of ``release`` that are as published once documents left and came back."""
    rows = pl.scan_parquet(release / rebuild_check.DATA)
    gone = rows.select("url").unique().sort("url").collect().gather_every(2)
    for file in release.glob(rebuild_check.DATA):
        left = pl.read_parquet(file).join(gone, on="url", how="anti", maintain_order="left")
        if left.height:
            parquet.save(work / file.relative_to(release), left)
    taken = rows.join(gone.lazy(), on="url", how="semi").collect()
    # An article that is two documents has one address, and the places of each.
    taken = taken.with_columns(
        doc_key=pl.concat_str("url", pl.col("polygon_ids").list.join(" "), separator=" ")
    )
    places = taken.select("doc_key", *META_COLUMNS).unique("doc_key")
    new = add.placed(taken.select(split.COLUMNS), places)
    add.add(new, work, work)
    modelled = pl.exclude(new.columns)
    published = rows.with_columns(pl.when(~pl.col("url").is_in(gone["url"].implode())).then(modelled))
    wrong = rebuild_check.changed(pl.scan_parquet(work / rebuild_check.DATA), published, "id")
    return _told("rows as published once added again", wrong, rows.select(pl.len()).collect().item(), 1.0)


def check(revision: str, work: Path, region: str, at_least: float) -> list[Mark]:
    """What is the same for ``region``: its sentences split again (``at_least``), its rows added again."""
    release, again = work / "release", work / "again"
    for folder in (release, again):  # another region or release may have left its files there
        shutil.rmtree(folder, ignore_errors=True)
    rev = hub.revision_of(REPO, revision)
    rebuild_check.fetch(rev, release, [region])
    rows = pl.read_parquet(release / rebuild_check.DATA, columns=split.PUBLISHED)
    documents = pl.read_parquet(release / "texts/wiki*/documents/*.parquet")
    pages, sections = texts(rev, rows, documents)
    sat = split.Sat()
    made = pl.concat([split.pages(pages, sat, GlotLid()), split.articles(sections, sat)])
    published = rows.filter(
        pl.col("source").is_in(rebuild.ARTICLES) | pl.col("url").is_in(pages["url"].implode())
    )
    wrong = rebuild_check.changed(made.lazy(), published.lazy(), "id")
    return [
        added_again(release, again),
        _told("sentences made again", wrong, published.height, at_least),
    ]
