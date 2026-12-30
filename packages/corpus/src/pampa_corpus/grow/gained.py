"""The places that the shared rule adds to the Corpus, over all the extracts, and the texts that they name.

``extract.SHARED_RULES`` keeps the relations that the published rules dropped (ADR 0007). ``scan`` reads each
extract once and writes what it gains to four folders, one file per extract: the ``polygons``, the ``pages``
that their website tags name, and the ``articles`` that their Wikidata and Wikipedia tags name. A last file in
``done`` says that the extract is complete, so a run that starts again goes on.

    pampa-corpus gained-scan --out gained/ --part 0/3
"""

from collections.abc import Iterable
from pathlib import Path

import polars as pl
from pampa_common import parquet
from pampa_common.log import counted, say

from pampa_corpus import extract, geofabrik, hub, rebuild
from pampa_corpus.defaults import Source
from pampa_corpus.grow import wiki

POLYGONS, PAGES, ARTICLES, DONE = "polygons", "pages", "articles", "done"


def of_extract(pbf: Path, stem: str) -> dict[str, pl.DataFrame]:
    """What the shared rule gains in ``pbf``: a table for each folder of ``scan``."""
    polygons = extract.gained(pbf)
    candidates, pages = rebuild.stage(polygons, stem)
    counts = [(str(source), frame.height) for source, frame in polygons.items()]
    return {
        POLYGONS: candidates,
        PAGES: pages,
        ARTICLES: wiki.named(polygons[Source.WIKI]),
        DONE: pl.DataFrame(counts, ["source", "polygons"], orient="row"),
    }


def scan(stems: Iterable[str], out: Path, work: Path) -> None:
    """Write what each extract ``<stem>.osm.pbf`` gains to ``out``, one extract on disk at a time."""
    index = hub.download(geofabrik.EXTRACTS, geofabrik.INDEX, geofabrik.EXTRACTS_REVISION, work)
    for stem in counted(list(stems), "extracts scanned"):
        if (out / DONE / f"{stem}.parquet").exists():
            continue
        pbf = hub.download(geofabrik.EXTRACTS, f"{stem}.osm.pbf", geofabrik.EXTRACTS_REVISION, work)
        geofabrik.check([pbf], index)
        for folder, table in of_extract(pbf, stem).items():  # ``done`` is the last one
            path = out / folder / f"{stem}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            parquet.save(path, table)
        pbf.unlink()
        say(f"{stem}: done")
