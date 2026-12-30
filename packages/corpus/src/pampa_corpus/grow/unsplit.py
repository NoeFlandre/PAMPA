"""The Wikipedia articles that a release holds in ``texts/`` but never split into sentences.

The first releases compared the code of an edition with the 85 codes of SaT, so ``simple`` was not English and
none of its articles reached ``data/``. ``split.CLOSE_EDITIONS`` names the editions that SaT can split all the
same (ADR 0008). Their text is already in the release: nothing is read from Wikipedia again.

An article that has sentences in ``data/`` is left out, so nothing is split twice.
"""

import polars as pl
import pyarrow.dataset as ds

from pampa_corpus import hub, rebuild
from pampa_corpus.grow import split, stored
from pampa_corpus.normalize.languages import normalize

_DOCUMENT = ["document_id", "project", "language", "revision_id"]


def _addresses(rev: hub.Revision, urls: pl.Series) -> pl.DataFrame:
    """Which of ``urls`` have sentences in the release. Only the files of their languages are read."""
    labels = sorted({normalize(edition, "wikimedia") for edition in split.CLOSE_EDITIONS})
    folders = [f"data/wikipedia/{label}/" for label in labels]
    return stored.read(rev, folders, ["url"], ds.field("url").isin(urls.to_arrow())).unique()


def documents(rev: hub.Revision) -> pl.DataFrame:
    """The ``document_id`` of each article of these editions that has no sentence in the release."""
    close = ds.field("language").isin(sorted(split.CLOSE_EDITIONS))
    addresses = rebuild.permalinks(stored.read(rev, ["texts/wikipedia/documents/"], _DOCUMENT, close))
    missing = addresses.join(_addresses(rev, addresses["url"].unique()), on="url", how="anti")
    return missing.select(document_id="doc_key").sort("document_id")


def _of(found: pl.DataFrame) -> ds.Expression:
    return ds.field("document_id").isin(found["document_id"].to_arrow())


def sections(rev: hub.Revision) -> pl.DataFrame:
    """The sections of ``documents``, as ``split.articles`` takes them."""
    return stored.read(rev, ["texts/wikipedia/sections/"], split.SECTION, _of(documents(rev)))


def links(rev: hub.Revision) -> pl.DataFrame:
    """(``doc_key``, ``polygon_id``) of the places of ``documents``."""
    columns = ["document_id", "polygon_id", "osm_id"]
    return rebuild.wiki_links(stored.read(rev, ["texts/osm/wiki_links/"], columns, _of(documents(rev))))
