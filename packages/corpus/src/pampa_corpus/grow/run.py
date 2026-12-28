"""Add the new texts of a region to the Corpus, on this computer: ``pampa-corpus grow``.

It finds the web pages and the articles that a release does not have (``grow.find``, ``grow.wiki``), reads
them (``grow.web``), splits them (``grow.split``) and adds their rows to a copy of the files that change
(``grow.add``). Nothing is uploaded.
"""

import shutil
from pathlib import Path

import polars as pl
from pampa_common.log import say, stage

from pampa_corpus import extract, hub, rebuild
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import add, find, split, stored, web, wiki
from pampa_corpus.grow.archive import CommonCrawl, Copy
from pampa_corpus.grow.kept import kept
from pampa_corpus.normalize.regions import SUFFIX
from pampa_corpus.translate.models import GlotLid


def _pages(urls: pl.Series, visitor: web.Web, work: Path, *, lost: bool) -> pl.DataFrame:
    """The web pages of ``urls`` that have a text. With ``lost``, or a copy of those that are gone."""
    pages = kept(work / "pages.parquet", urls, dict.fromkeys(web.Page._fields, pl.String), visitor.page)
    read = [pages.filter(text_status="success").select("url", "text")]
    gone = pages.filter(pl.col("reason").is_in(web.LOST))["url"]
    if lost and not gone.is_empty():
        archive, columns = CommonCrawl(work / "crawls"), dict.fromkeys(Copy._fields, pl.String)
        copies = kept(work / "copies.parquet", gone, columns, archive.page)
        read.append(copies.filter(text_status="success").select("url", "text"))
    return pl.concat(read).sort("url")


def grow(revision: str, region: str, pbf: Path | None, work: Path, *, lost: bool = False) -> list[Path]:
    """The files of ``data/`` that change, in ``work/out``, once the new texts of ``region`` joined them.

    With ``lost``, the web pages that the release could not read are read again, or their copy in an archive.
    """
    release, out = work / "release", work / "out"
    for folder in (release, out):  # another region or release may have left its files there
        shutil.rmtree(folder, ignore_errors=True)
    rev = hub.revision_of(REPO, revision)
    with stage("polygons read"):
        polygons = extract.extract_all(pbf or find.extract_of(region, work))
        candidates, links = rebuild.stage(polygons, f"{region}{SUFFIX}")
    visitor = web.Web()
    links = find.new_addresses(links, rev, lost=lost)
    pages = _pages(links["doc_key"], visitor, work, lost=lost)
    article_links, sections = wiki.articles(polygons[extract.Source.WIKI], rev, visitor, work)
    if pages.is_empty() and sections.is_empty():
        return []
    sat = split.Sat()
    sentences = pl.concat([split.pages(pages, sat, GlotLid()), split.articles(sections, sat)])
    rows = add.placed(sentences, find.places(candidates, pl.concat([links, article_links]), rev))
    say(f"{rows.height:,} new sentences")
    stored.fetch_files_for(rows, rev, release)
    return add.add(rows, release, out)
