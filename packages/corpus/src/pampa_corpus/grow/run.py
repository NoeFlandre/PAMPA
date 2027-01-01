"""Add the new texts of a region to the Corpus, on this computer: ``pampa-corpus grow``.

It finds the web pages and the articles that a release does not have (``grow.find``, ``grow.wiki``), reads
them (``grow.web``), splits them (``grow.split``) and adds their rows to a copy of the files that change
(``grow.add``), with their texts and their polygons (``grow.tables``). ``propose`` then opens a pull request,
when asked. Without it, nothing is uploaded.
"""

import shutil
from pathlib import Path

import polars as pl
from pampa_common.failures import CannotRunError
from pampa_common.log import say, stage

from pampa_corpus import extract, hub, rebuild
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import add, find, split, stored, tables, web, wiki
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
        archive, columns = CommonCrawl(work / "crawls", gone), dict.fromkeys(Copy._fields, pl.String)
        copies = kept(work / "copies.parquet", gone, columns, archive.page)
        read.append(copies.filter(text_status="success").select("url", "text"))
    return pl.concat(read).sort("url")


def read_lost(revision: str, work: Path) -> int:
    """Read every page that the release could not, or a copy, and say how many have a text now.

    They are kept in ``work``, where ``grow`` with ``lost`` finds them for its region.
    """
    addresses = find.failed_addresses(hub.revision_of(REPO, revision))
    return _pages(addresses, web.Web(), work, lost=True).height


def grow(revision: str, region: str, pbf: Path | None, work: Path, *, lost: bool = False) -> list[Path]:
    """The files that change or are new, in ``work/out``, once the new texts of ``region`` joined.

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
    links = links.join(pages, left_on="doc_key", right_on="url", how="semi")
    places = find.places(candidates, pl.concat([links, article_links]), rev)
    rows = add.placed(sentences, places.documents)
    say(f"{rows.height:,} new sentences")
    stored.fetch_files_for(rows, rev, release)
    texts = {
        tables.SHAPES: tables.shapes(candidates, places.polygons),
        "texts/website/pages": tables.pages(polygons[extract.Source.WEBSITE], pages, sentences),
        "texts/osm/website_links": tables.website_links(links),
        **tables.of_articles(article_links, sections, region),
    }
    return [*add.add(rows, release, out), *tables.write(texts, rev, out)]


def refuse(revision: str, *, lost: bool) -> None:
    """Stop when no pull request can be made: with ``lost``, or if ``revision`` is not the newest version."""
    if lost:
        raise CannotRunError(
            "--propose does not work with --lost: a page read again would be in texts/website/pages twice.",
            "Run it again without --propose. The files stay in the --work folder.",
        )
    if hub.revision_of(REPO, revision) != hub.revision(REPO):
        raise CannotRunError(
            f"{revision} is not the newest version of {REPO}, which a pull request adds to.",
            "Run it again with --revision main.",
        )


def propose(files: list[Path], work: Path, revision: str, region: str) -> int:
    """Open a pull request of the dataset with the ``files`` of ``work/out``; returns its number.

    It stays a draft, which cannot be merged: its sentences have no label, translation nor vector yet.
    """
    adds = {file.relative_to(work / "out").as_posix(): file for file in files}
    published = hub.list_files(REPO, hub.revision_of(REPO, revision))
    added = sorted({str(Path(name).parent) for name in adds.keys() - published})
    operations = hub.operations(adds, [])
    for change in tables.layouts(published, added).values():
        operations += hub.operations({}, change.deletes, change.copies)
    number = hub.open_pull_request(REPO, f"New texts of {region}")
    hub.commit_to_pr(REPO, number, operations, f"New texts of {region}")
    return number
