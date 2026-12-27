"""Add the new texts of a region to the Corpus, on this computer: ``pampa-corpus grow``.

It finds the addresses that a release does not have (``grow.find``), reads them (``grow.web``), splits them
(``grow.split``) and adds their rows to a copy of the files that change (``grow.add``). Nothing is uploaded.
"""

import shutil
from itertools import batched
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import say

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.grow import add, find, split, stored, web
from pampa_corpus.translate.models import GlotLid

PAGES = "pages.parquet"
SAVED_EVERY = 500  # web pages


def _pages(urls: list[str], file: Path) -> pl.DataFrame:
    """What ``urls`` say, kept in ``file``: a run that starts again reads only the addresses it lacks."""
    schema = dict.fromkeys(web.Page._fields, pl.String)
    pages = pl.read_parquet(file) if file.exists() else pl.DataFrame(schema=schema)
    known, visitor = set(pages["url"]), web.Web()
    for some in batched((url for url in urls if url not in known), SAVED_EVERY, strict=False):
        found = pl.DataFrame(visitor.pages(some), schema=schema, orient="row")
        pages = pl.concat([pages, found])
        parquet.save(file, pages)
    return pages.filter(pl.col("url").is_in(urls)).sort("url")


def grow(revision: str, region: str, pbf: Path | None, work: Path) -> list[Path]:
    """The files of ``data/`` that change, in ``work/out``, once the new texts of ``region`` joined them."""
    release, out = work / "release", work / "out"
    for folder in (release, out):  # another region or release may have left its files there
        shutil.rmtree(folder, ignore_errors=True)
    rev = hub.revision_of(REPO, revision)
    places = find.web_pages(pbf or find.extract_of(region, work), region, rev)
    pages = _pages(places["doc_key"].to_list(), work / PAGES)
    for status, count in pages.group_by("text_status").len().sort("text_status").iter_rows():
        say(f"{count:,} web pages: {status}")
    texts = pages.filter(text_status="success")
    if texts.is_empty():
        return []
    rows = add.placed(split.pages(texts, split.Sat(), GlotLid()), places)
    say(f"{rows.height:,} new sentences")
    stored.fetch_files_for(rows, rev, release)
    return add.add(rows, release, out)
