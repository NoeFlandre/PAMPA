"""Find the texts of a region that a release does not have, from the tags of OpenStreetMap."""

from pathlib import Path

import polars as pl
import pyarrow.dataset as ds
from pampa_common.log import stage

from pampa_corpus import extract, geofabrik, hub, rebuild
from pampa_corpus.build.assemble import META_COLUMNS, doc_meta
from pampa_corpus.grow import stored
from pampa_corpus.normalize.regions import SUFFIX

_PLACES = ["polygon_id", *(column for column in META_COLUMNS if column != "polygon_ids")]


def extract_of(region: str, work: Path) -> Path:
    """The extract of ``region`` that the releases are made from."""
    return hub.download(
        geofabrik.EXTRACTS, f"{region}{SUFFIX}.osm.pbf", geofabrik.EXTRACTS_REVISION, work / "pbf"
    )


@stage("new web addresses found")
def web_pages(pbf: Path, region: str, rev: hub.Revision) -> pl.DataFrame:
    """The addresses in the tags of ``pbf`` that the release never read, with the places of their polygons.

    One row per address, as ``build.assemble.doc_meta``. An address that the release tried and could not read
    is not new. A polygon that the release has keeps its published place, so that its rows agree.
    """
    candidates, links = rebuild.stage(extract.extract_all(pbf), f"{region}{SUFFIX}")
    known = stored.read(
        rev, ["texts/website/pages/"], ["url"], ds.field("url").isin(links["doc_key"].unique().to_arrow())
    )
    new = links.join(known, left_on="doc_key", right_on="url", how="anti")
    kept, _ = rebuild.places(candidates.lazy(), new.lazy())
    ids = ds.field("polygon_id").isin(new["polygon_id"].unique().to_arrow())
    published = stored.read(rev, ["polygons/shapes/"], _PLACES, ids)
    others = kept.select(_PLACES).join(published, on="polygon_id", how="anti")
    polygons = pl.concat([published, others], how="vertical_relaxed")
    return doc_meta(new.lazy(), polygons.lazy()).sort("doc_key").collect()
