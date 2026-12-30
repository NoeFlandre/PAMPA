"""What to read for the places that ``grow.gained`` found: the pages and the articles that no release has.

    pampa-corpus gained-list --folder gained/ --revision v5.4 --out listed/

It writes ``pages.parquet`` and ``articles.parquet``, one row per address, with the ``polygon_ids`` of the
places that name it, and ``known.parquet``, the same for the texts that the release already has.
"""

from pathlib import Path

import polars as pl
import pyarrow.dataset as ds
from pampa_common import parquet

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import gained, sitelinks, stored
from pampa_corpus.grow.split import SAT_LANGUAGES
from pampa_corpus.rebuild import ARTICLES

_DOCUMENTS = [f"texts/{project}/documents/" for project in ARTICLES]
_NAME = ["project", "language", "title"]
_PLACES = pl.col("polygon_id").unique().sort().alias("polygon_ids")


def _table(folder: Path, name: str) -> pl.DataFrame:
    """The rows of every extract in ``folder/name``, each once: extracts overlap."""
    return pl.read_parquet(folder / name / "*.parquet").unique()


def pages(links: pl.DataFrame, rev: hub.Revision) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the new addresses of ``links`` with their places; the links to pages whose text the release has).

    An address that the release tried and could not read is in neither: it is not new.
    """
    asked = ds.field("url").isin(links["doc_key"].unique().to_arrow())
    tried = stored.read(rev, ["texts/website/pages/"], ["url", "text_status"], asked).unique()
    new = links.join(tried, left_on="doc_key", right_on="url", how="anti")
    read = tried.filter(text_status="success").select("url").unique()
    known = links.join(read, left_on="doc_key", right_on="url", how="semi")
    return new.group_by(url="doc_key").agg(_PLACES).sort("url"), known


def _direct(names: pl.DataFrame) -> pl.DataFrame:
    """The articles that a ``wikipedia`` tag names, for the places without a ``wikidata`` tag."""
    named = names.filter(pl.col("wikidata").is_null() & pl.col("language").is_in(SAT_LANGUAGES))
    return named.with_columns(project=pl.lit(ARTICLES[0])).select("polygon_id", "wikidata", *_NAME)


def articles(names: pl.DataFrame, rev: hub.Revision, dump: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the new articles of ``names`` with their places; the links to documents that the release has)."""
    columns = ["document_id", "wikidata", *_NAME]
    asked = ds.field("wikidata").isin(names["wikidata"].drop_nulls().unique().to_arrow())
    named = ds.field("title").isin(names["title"].drop_nulls().unique().to_arrow())
    documents = stored.read(rev, _DOCUMENTS, columns, asked | named)
    direct = _direct(names)
    known = pl.concat([
        names.join(documents, on="wikidata").select("document_id", "polygon_id"),
        direct.join(documents, on=_NAME).select("document_id", "polygon_id"),
    ])  # fmt: skip
    unknown = names.join(documents, on="wikidata", how="anti").drop_nulls("wikidata")
    linked = unknown.select("polygon_id", "wikidata").join(
        sitelinks.articles(set(unknown["wikidata"]), dump), on="wikidata"
    )
    new = pl.concat([linked, direct]).join(documents, on=_NAME, how="anti")
    listed = new.group_by(_NAME).agg(pl.col("wikidata").min(), _PLACES).sort(_NAME)
    urls = [sitelinks.address(*name) for name in listed.select(_NAME).iter_rows()]
    return listed.with_columns(url=pl.Series(urls, dtype=pl.String)), known.unique()


def write(folder: Path, revision: str, out: Path, work: Path) -> dict[str, int]:
    """Write the lists of the places in ``folder`` to ``out``, and return the counts."""
    rev = hub.revision_of(REPO, revision)
    new_pages, known_pages = pages(_table(folder, gained.PAGES), rev)
    new_articles, known_articles = articles(_table(folder, gained.ARTICLES), rev, sitelinks.fetch(work))
    links = pl.concat([known_pages, known_articles.select(doc_key="document_id", polygon_id="polygon_id")])
    known = links.group_by("doc_key").agg(_PLACES).sort("doc_key")
    out.mkdir(parents=True, exist_ok=True)
    tables = {"pages": new_pages, "articles": new_articles, "known": known}
    for name, table in tables.items():
        parquet.save(out / f"{name}.parquet", table)
    named = pl.concat([table["polygon_ids"].explode() for table in tables.values()])
    places = _table(folder, gained.POLYGONS)["polygon_id"]
    return {
        "places gained": places.n_unique(),
        "places that name a text": named.n_unique(),
        "places with a text of the release": known["polygon_ids"].explode().n_unique(),
        "pages to read": new_pages.height,
        "articles to read": new_articles.height,
    }
