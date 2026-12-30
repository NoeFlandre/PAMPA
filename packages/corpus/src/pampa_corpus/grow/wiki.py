"""Find and read the Wikipedia and Wikivoyage articles of a region that a release does not have.

A polygon names its articles by its ``wikidata`` tag, whose entity on Wikidata links to one article per
language, or by its ``wikipedia`` tag. The articles are read from their pages, because the ``robots.txt`` of
these sites refuses their API. Only the languages that ``grow.split`` splits are read.
"""

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any, NamedTuple
from urllib.parse import urlsplit

import polars as pl
import pyarrow.dataset as ds
from pampa_common.log import stage

from pampa_corpus import extract, hub
from pampa_corpus.grow import sitelinks, stored
from pampa_corpus.grow.article import Section, article
from pampa_corpus.grow.kept import kept
from pampa_corpus.grow.split import SAT_LANGUAGES
from pampa_corpus.grow.web import LeftOutError, Web
from pampa_corpus.normalize.osm import polygon_id
from pampa_corpus.rebuild import ARTICLES

ENTITY = "https://www.wikidata.org/wiki/Special:EntityData/"
_DOCUMENTS = [f"texts/{project}/documents/" for project in ARTICLES]
_PAGE = ["project", "language", "page_id"]
DOCUMENT = ["document_id", "wikidata", *_PAGE, "revision_id"]  # what names an article in ``texts/``


class Entity(NamedTuple):
    """The addresses of the articles that an entity of Wikidata links to."""

    url: str
    text_status: str
    reason: str | None = None
    articles: list[str] | None = None


class ArticlePage(NamedTuple):
    """An article, as its page gave it."""

    url: str
    text_status: str
    reason: str | None = None
    page_id: int | None = None
    revision_id: int | None = None
    sections: list[dict[str, Any]] | None = None


_SECTION = pl.Struct({"section_index": pl.Int64, "heading": pl.String, "level": pl.Int64, "text": pl.String})
_READ = {"url": pl.String, "text_status": pl.String, "reason": pl.String}
_ENTITY = {**_READ, "articles": pl.List(pl.String)}
ARTICLE = {**_READ, "page_id": pl.Int64, "revision_id": pl.Int64, "sections": pl.List(_SECTION)}


def edition(url: str) -> tuple[str, str]:
    """The project and the language of the article at ``url``."""
    language, project, *_ = str(urlsplit(url).hostname).split(".")
    return project, language


def _wanted(url: str) -> bool:
    project, language = edition(url)
    return project in ARTICLES and language in SAT_LANGUAGES


def _linked(content: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The addresses of the wanted articles in the data of one entity."""
    (entity,) = content["entities"].values()
    links = dict(entity["sitelinks"] or {})  # an empty one is a list
    return sorted(link["url"] for link in links.values() if _wanted(link["url"]))


def read_entity(web: Web, url: str) -> Entity:
    """The articles of the entity at ``url``."""
    try:
        _, answer = web.read(url, ("application/json",))
        return Entity(url, "success", None, _linked(json.loads(answer.content)))
    except LeftOutError as left:
        return Entity(url, left.status, left.reason)
    except (ValueError, LookupError, AttributeError, TypeError):
        return Entity(url, "fetch_error", "not an entity")


def read_article(web: Web, url: str) -> ArticlePage:
    """The article at ``url``."""
    try:
        _, answer = web.read(url, ("text/html",))
    except LeftOutError as left:
        return ArticlePage(url, left.status, left.reason)
    if (found := article(answer.content)) is None:
        return ArticlePage(url, "fetch_error", "no article")
    sections = [section._asdict() for section in found.sections]
    return ArticlePage(
        url, "success" if sections else "empty", None, found.page_id, found.revision_id, sections
    )


def named(polygons: pl.DataFrame) -> pl.DataFrame:
    """(``polygon_id``, ``wikidata``, ``language``, ``title``) of what the tags of ``polygons`` name.

    A polygon with a Wikidata id has a row for each of its ids. Another has one for each page that it names.
    """
    ids = polygons.select(polygon_id(pl.col("osm_type").cast(pl.String), pl.col("osm_id")).alias("id"))["id"]
    rows: list[tuple[str, str | None, str | None, str | None]] = []
    for polygon, text in zip(ids, polygons["tags"], strict=True):
        tags = json.loads(text)
        qids = extract.wikidata_ids(tags)
        rows += [(polygon, qid, None, None) for qid in qids]
        rows += [(polygon, None, *page) for page in extract.wikipedia_pages(tags) if not qids]
    schema = dict.fromkeys(("polygon_id", "wikidata", "language", "title"), pl.String)
    return pl.DataFrame(rows, schema=schema, orient="row").unique(maintain_order=True)


def _unknown(names: pl.DataFrame, rev: hub.Revision) -> pl.DataFrame:
    """The rows of ``names`` whose entity, or page, has no document in the release."""
    named_there = ds.field("wikidata").isin(names["wikidata"].drop_nulls().unique().to_arrow())
    titled = ds.field("title").isin(names["title"].drop_nulls().unique().to_arrow())
    known = stored.read(rev, _DOCUMENTS, ["project", "wikidata", "language", "title"], named_there | titled)
    pages = known.filter(project="wikipedia").select("language", "title")
    return names.join(known.select("wikidata"), on="wikidata", how="anti").join(
        pages, on=["language", "title"], how="anti"
    )


def _addresses(names: pl.DataFrame, web: Web, work: Path) -> pl.DataFrame:
    """(``polygon_id``, ``wikidata``, ``url``) of the articles that ``names`` leads to."""
    of_entities = names.drop_nulls("wikidata").with_columns(entity=ENTITY + pl.col("wikidata") + ".json")
    entities = kept(
        work / "entities.parquet", of_entities["entity"], _ENTITY, lambda url: read_entity(web, url)
    )
    linked = of_entities.join(entities, left_on="entity", right_on="url").explode("articles")
    direct = names.filter(pl.col("wikidata").is_null() & pl.col("language").is_in(SAT_LANGUAGES))
    urls = [
        sitelinks.address("wikipedia", language, title)
        for language, title in direct.select("language", "title").iter_rows()
    ]
    return pl.concat(
        [
            linked.select("polygon_id", "wikidata", url="articles").drop_nulls("url"),
            direct.select("polygon_id", "wikidata", url=pl.Series(urls, dtype=pl.String)),
        ]
    )


@stage("new articles read")
def articles(
    polygons: pl.DataFrame, rev: hub.Revision, web: Web, work: Path
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the document and the polygon of each link, the sections of the documents) of the new articles.

    ``polygons`` are those with a ``wikidata`` or a ``wikipedia`` tag (``extract.SCHEMA``). An entity with a
    document in the release is not looked up again, nor is an article read twice under two names.
    """
    addresses = _addresses(_unknown(named(polygons), rev), web, work)
    pages = kept(work / "articles.parquet", addresses["url"], ARTICLE, lambda url: read_article(web, url))
    editions = pl.DataFrame(
        [edition(url) for url in pages["url"]], schema=dict.fromkeys(_PAGE[:2], pl.String), orient="row"
    )
    return documents(addresses.join(pages.hstack(editions).filter(text_status="success"), on="url"), rev)


def documents(found: pl.DataFrame, rev: hub.Revision) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the document and the polygon of each link, the sections of the documents) of the articles ``found``.

    ``found`` has one row per polygon and article that was read. An article of the release is left out.
    One that was read under two names is one document.
    """
    ids = ds.field("page_id").isin(found["page_id"].unique().to_arrow())
    found = found.join(stored.read(rev, _DOCUMENTS, _PAGE, ids), on=_PAGE, how="anti")
    key = pl.concat_str(pl.col("wikidata").fill_null("osm"), *_PAGE, "revision_id", separator=":")
    kept = found.sort("wikidata", "revision_id", nulls_last=True).unique(_PAGE, keep="first")
    kept = kept.with_columns(document_id=key).sort("document_id")
    sections = kept.explode("sections").unnest("sections")
    links = found.join(kept.select(*_PAGE, "document_id"), on=_PAGE)
    links = links.select(doc_key="document_id", polygon_id="polygon_id").unique(maintain_order=True)
    return links, sections.select(*DOCUMENT, *Section._fields, page_url="url")
