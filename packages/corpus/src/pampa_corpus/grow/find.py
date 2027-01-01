"""Find what the polygons of an extract name in their tags and a release does not have."""

from pathlib import Path
from typing import NamedTuple

import polars as pl
import pyarrow.dataset as ds

from pampa_corpus import geofabrik, hub, rebuild
from pampa_corpus.build.assemble import META_COLUMNS, doc_meta
from pampa_corpus.grow import stored
from pampa_corpus.normalize.regions import SUFFIX

FAILED = ("fetch_error", "unsafe_url")  # an address without a site counts as unsafe in the releases
_PLACES = ["polygon_id", *(column for column in META_COLUMNS if column != "polygon_ids")]


def extract_of(region: str, work: Path) -> Path:
    """The extract of ``region`` that the releases are made from."""
    return hub.download(
        geofabrik.EXTRACTS, f"{region}{SUFFIX}.osm.pbf", geofabrik.EXTRACTS_REVISION, work / "pbf"
    )


def failed_addresses(rev: hub.Revision) -> pl.Series:
    """Every address of the release that it could not read, of all regions."""
    could_not = ds.field("text_status").isin(FAILED)
    return stored.read(rev, ["texts/website/pages/"], ["url"], could_not)["url"].unique().sort()


def new_addresses(links: pl.DataFrame, rev: hub.Revision, *, lost: bool = False) -> pl.DataFrame:
    """The ``links`` (``rebuild.website_links``) to web pages that the release never tried to read.

    With ``lost``, also those that it could not read.
    """
    tried = ds.field("url").isin(links["doc_key"].unique().to_arrow())
    known = stored.read(rev, ["texts/website/pages/"], ["url", "text_status"], tried)
    if lost:
        known = known.filter(~pl.col("text_status").is_in(FAILED))
    return links.join(known, left_on="doc_key", right_on="url", how="anti")


class Places(NamedTuple):
    """The place of each document (``build.assemble.doc_meta``), and the polygons that a release lacks."""

    documents: pl.DataFrame
    polygons: pl.DataFrame


def places(candidates: pl.DataFrame, links: pl.DataFrame, rev: hub.Revision) -> Places:
    """The places of the documents of ``links``.

    ``candidates`` are the polygons of the extract. One that the release has keeps its published place, so
    that its rows agree.
    """
    kept, _ = rebuild.places(candidates.lazy(), links.lazy())
    ids = ds.field("polygon_id").isin(links["polygon_id"].unique().to_arrow())
    published = stored.read(rev, ["polygons/shapes/"], _PLACES, ids)
    new = kept.join(links, on="polygon_id", how="semi").join(published, on="polygon_id", how="anti")
    polygons = pl.concat([published, new.select(_PLACES)], how="vertical_relaxed")
    return Places(doc_meta(links.lazy(), polygons.lazy()).collect(), new)
