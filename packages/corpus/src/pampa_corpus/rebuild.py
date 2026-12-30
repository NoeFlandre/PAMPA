"""The Corpus from the Geofabrik extracts and ``texts/`` (v5.0), with no ``sources/`` in between.

Up to v4.0.2 the build read its polygons and their links to texts from ``sources/``: three upstream datasets,
each with its own polygon table, id scheme and centroid. From v5.0 they come from one place:

* **polygons**: ``pampa-corpus extract`` on each Geofabrik extract, all three selections in one
  ``osmium export``.
  Every polygon gets its attributes by one rule (``places``), whichever source kept it.
* **links** from a text to its polygons: a website's URL is the polygon's own ``website`` or
  ``contact:website`` tag; an article's polygons are those its fetch resolved (``texts/osm/wiki_links``,
  whose older rows hold libosmium's area ids, #226); a description's polygon is the one whose tag it is
  (``texts/osm/descriptions``).
* **sentences** and everything the models gave them (labels, translations, vectors) are the release's own,
  keyed by row ``id``: they are not made again. ``doc_keys`` finds each row's text again, so that the row
  takes its places from the links above (``reattach``).

The sentences are kept as the release has them because they are not a function of ``texts/`` alone: v4.0
split the pages SaT had left whole and stripped Wikipedia's edit links (ADR 0005).

It fits a computer with 16 GB of memory: only the polygons' attributes and the links are held whole. The
geometries are read one region at a time (``shapes``), and the sentences one file at a time, then put in order
through files on disk (``rewrite``).
"""

import json
import shutil
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import TypedDict

import numpy as np
import polars as pl
import shapely
from pampa_common import log, parquet
from pampa_common.failures import CannotRunError
from pampa_common.files import save_text
from pampa_common.log import counted, say
from pampa_common.osm import area_polygon_id
from pampa_common.rows import rows as typed_rows

from pampa_corpus import extract, facts, geofabrik, hub, links
from pampa_corpus.build.assemble import (
    META_COLUMNS,
    doc_meta,
    pick_polygons,
    region_priority,
)
from pampa_corpus.build.assemble import POLYGON_COLUMNS as SHAPE_COLUMNS
from pampa_corpus.build.assemble import row_id as build_row_id
from pampa_corpus.build.pipeline import POLYGONS_PER_SHARD, ROWS_PER_SHARD
from pampa_corpus.build.release import REPO
from pampa_corpus.build.write import ROW_GROUP_SIZE, SHAPE_ROW_GROUP, write_stream
from pampa_corpus.links import article_place
from pampa_corpus.normalize.osm import polygon_id, primary_tag
from pampa_corpus.normalize.regions import SUFFIX, located

FULL_TURN = 360  # degrees of longitude
RADIUS = 6_371_007.181  # metres: the authalic sphere, whose areas equal the WGS84 ellipsoid's
POLYGON_COLUMNS = ["polygon_id", "name", "osm_tag", "lat", "lon", "area_m2", "geometry"]
LINK_COLUMNS = ["doc_key", "polygon_id"]
WEBSITE_TAGS = ("website", "contact:website")


# --- polygons -----------------------------------------------------------------------------------------------


def _laea(lon: np.ndarray, lat: np.ndarray, lon0: float, lat0: float) -> tuple[np.ndarray, np.ndarray]:
    """Lambert azimuthal equal-area projection of the sphere, centred on (``lon0``, ``lat0``), in metres."""
    lam, phi, lam0, phi0 = np.radians(lon), np.radians(lat), np.radians(lon0), np.radians(lat0)
    cos_c = np.sin(phi0) * np.sin(phi) + np.cos(phi0) * np.cos(phi) * np.cos(lam - lam0)
    k = np.sqrt(2 / (1 + cos_c))
    x = RADIUS * k * np.cos(phi) * np.sin(lam - lam0)
    y = RADIUS * k * (np.cos(phi0) * np.sin(phi) - np.sin(phi0) * np.cos(phi) * np.cos(lam - lam0))
    return x, y


def _inverse(x: float, y: float, lon0: float, lat0: float) -> tuple[float, float]:
    """The (lon, lat) in degrees of a point of ``_laea``'s plane."""
    rho = float(np.hypot(x, y))
    if rho == 0:
        return lon0, lat0
    c = 2 * np.arcsin(rho / (2 * RADIUS))
    phi0, lam0 = np.radians(lat0), np.radians(lon0)
    phi = np.arcsin(np.cos(c) * np.sin(phi0) + y * np.sin(c) * np.cos(phi0) / rho)
    lam = lam0 + np.arctan2(x * np.sin(c), rho * np.cos(phi0) * np.cos(c) - y * np.sin(phi0) * np.sin(c))
    return float(np.degrees(lam)), float(np.degrees(phi))


def _unwrapped(geometry: shapely.Geometry) -> shapely.Geometry:
    """``geometry``, made continuous across the antimeridian when that narrows its span of longitudes (#432).

    OpenStreetMap splits a polygon at ±180°, so its parts sit at both ends of the map and its box spans the
    globe. Moving the parts that lie wholly west of 0° a full turn east puts them back next to the others.
    """
    west, _, east, _ = shapely.bounds(geometry)
    if east - west <= FULL_TURN / 2:
        return geometry
    parts = shapely.get_parts(geometry)
    western = shapely.bounds(parts)[:, 2] < 0
    parts[western] = shapely.transform(parts[western], lambda xy: xy + np.array([FULL_TURN, 0]))
    moved = shapely.multipolygons(parts)
    moved_west, _, moved_east, _ = shapely.bounds(moved)
    return moved if moved_east - moved_west < east - west else geometry


def place(geometry: shapely.Geometry) -> tuple[float, float, float]:
    """(lat, lon, area in m²) of a polygon: its centroid and area on an equal-area plane centred on it.

    A polygon split at the antimeridian is first made whole (``_unwrapped``), so the plane is centred on it.
    One that crosses itself is taken as the parts it encloses, and one that encloses nothing is an error.
    """
    solid = extract.repaired(geometry)
    whole = _unwrapped(solid)
    if extract.across_antimeridian(whole):  # its corners alone are too far apart to draw it on the plane
        whole = shapely.segmentize(whole, 1.0)
    west, south, east, north = shapely.bounds(whole)
    # The polygon is whole here (_unwrapped), so west is west of east.
    # ast-grep-ignore: middle-of-two-longitudes
    lon0, lat0 = (west + east) / 2, (south + north) / 2
    plane = shapely.transform(whole, lambda xy: np.column_stack(_laea(xy[:, 0], xy[:, 1], lon0, lat0)))
    area = float(shapely.area(plane))
    if not area > 0:
        raise ValueError(f"no area, so no place: {geometry.wkt[:200]}")
    centre = shapely.centroid(plane)
    lon, lat = _inverse(shapely.get_x(centre), shapely.get_y(centre), lon0, lat0)
    return lat, (lon + FULL_TURN / 2) % FULL_TURN - FULL_TURN / 2, area


def measured(polygons: pl.DataFrame) -> pl.DataFrame:
    """``polygons`` with the ``lat``, ``lon`` and ``area_m2`` that ``place`` finds in their ``geometry``."""
    found = [place(g) for g in shapely.from_wkb(polygons["geometry"].to_numpy())]
    places = np.array(found, dtype=np.float64).reshape(-1, 3)  # pragma: no mutate (-2 reshapes alike)
    return polygons.with_columns(lat=places[:, 0], lon=places[:, 1], area_m2=places[:, 2])


def polygons(extracted: pl.DataFrame) -> pl.DataFrame:
    """The polygons of ``extract.SCHEMA`` as the build stages them (``POLYGON_COLUMNS``)."""
    named = extracted.select(
        polygon_id=polygon_id(pl.col("osm_type").cast(pl.String), pl.col("osm_id")),
        name="name",
        osm_tag=primary_tag(pl.col("tags")),
        geometry="geometry",
    )
    return measured(named).select(POLYGON_COLUMNS)


# --- links --------------------------------------------------------------------------------------------------


def website_links(extracted: pl.DataFrame) -> pl.DataFrame:
    """(URL, polygon) for each ``website`` and ``contact:website`` tag: as the upstream fetched them."""
    ids = polygon_id(pl.col("osm_type").cast(pl.String), pl.col("osm_id"))
    urls = [
        extracted.select(doc_key=pl.col("tags").str.json_path_match(f'$["{tag}"]'), polygon_id=ids)
        for tag in WEBSITE_TAGS
    ]
    return pl.concat(urls).drop_nulls().unique().sort(LINK_COLUMNS)


def wiki_links(links: pl.DataFrame) -> pl.DataFrame:
    """(document, polygon) of ``texts/osm/wiki_links``."""
    return links.select(doc_key="document_id", polygon_id=article_place()).unique().sort(LINK_COLUMNS)


def description_links(tags: pl.DataFrame) -> pl.DataFrame:
    """(description, polygon) of ``texts/osm/descriptions``."""
    ids = polygon_id(pl.col("osm_type"), pl.col("osm_id"))
    return tags.select(doc_key="description_identity", polygon_id=ids).unique().sort(LINK_COLUMNS)


# --- each row's text again ----------------------------------------------------------------------------------


def permalinks(documents: pl.DataFrame) -> pl.DataFrame:
    """(``url``, ``doc_key``) of Wikipedia and Wikivoyage documents; a row's ``url`` is their permalink."""
    url = pl.format("https://{}.{}.org/w/index.php?oldid={}", "language", "project", "revision_id")
    return documents.select(url=url, doc_key="document_id").unique()


def description_ids(descriptions: pl.DataFrame) -> pl.DataFrame:
    """(``id``, ``doc_key``) of every sentence of the descriptions: one per SaT sentence, or the whole value.

    A description SaT did not split (its language unsupported or not detected) is one sentence, at 0.
    """
    count = pl.max_horizontal(pl.col("sentences").list.len().fill_null(0), pl.lit(1))
    keys = descriptions.select(doc_key="description_identity", position=pl.int_ranges(0, count)).explode(
        "position"
    )
    return (
        keys.unique()
        .with_columns(source=pl.lit("osm_description"), position=pl.col("position").cast(pl.Int64))
        .select(build_row_id(), "doc_key")
    )


SLACK = 1_000  # positions tried past a shared permalink's row count: rows the release dropped leave gaps


def owners(shared: pl.DataFrame) -> pl.DataFrame:
    """(``id``, ``doc_key``) of rows whose permalink several documents share: the document holding each row.

    A row's ``id`` is ``row_id`` of its document and position, so each candidate document's ids are made for
    every position up to the permalink's row count (plus ``SLACK``) and matched; a row matched by none is left
    out. One pass over all positions at once, not a search per row.
    """
    counts = shared.group_by("source", "url").agg(n=pl.col("id").n_unique() + SLACK)
    tries = shared.select("source", "url", "doc_key").unique().join(counts, on=["source", "url"])
    made = tries.with_columns(position=pl.int_ranges(0, "n")).explode("position").with_columns(build_row_id())
    return made.join(shared.select("id").unique(), on="id", how="semi").select("id", "doc_key").unique("id")


ARTICLES = ("wikipedia", "wikivoyage")


@dataclass(frozen=True)
class Keys:
    """How a row finds its text again: the permalinks of the articles, and the ids of the descriptions."""

    single: pl.DataFrame  # (url, doc_key) of the permalinks of one document
    shared: pl.DataFrame  # (url, doc_key) of the permalinks that several documents share
    descriptions: pl.DataFrame  # (id, doc_key), as ``description_ids``

    @classmethod
    def of(cls, wiki: pl.DataFrame, descriptions: pl.DataFrame) -> "Keys":
        """The keys of ``permalinks`` and ``description_ids``."""
        shared = pl.col("url").is_duplicated()
        return cls(wiki.filter(~shared), wiki.filter(shared), descriptions)

    def owned(self, rows: pl.LazyFrame) -> pl.DataFrame:
        """``owners`` of the articles of ``rows`` with a shared permalink: every file of a partition at once.

        A document's rows can be in two files, and ``owners`` counts them all.
        """
        articles = rows.filter(pl.col("source").is_in(ARTICLES)).select("id", "source", "url")
        return owners(articles.join(self.shared.lazy(), on="url").collect(engine="streaming"))


def doc_keys(rows: pl.DataFrame, keys: Keys, owned: pl.DataFrame) -> pl.DataFrame:
    """``rows`` of ``data/``, in order, with the ``doc_key`` of their text: none when it is not found.

    A website row's text is its ``url``. An article's is the document of its permalink, or the one in
    ``owned`` (``Keys.owned``) when several share it. A description's is the one
    whose sentence has its ``id``.
    """
    source = pl.col("source")
    found = (
        rows.join(keys.single.rename({"doc_key": "_single"}), on="url", how="left", maintain_order="left")
        .join(owned.rename({"doc_key": "_owned"}), on="id", how="left", maintain_order="left")
        .join(keys.descriptions.rename({"doc_key": "_tag"}), on="id", how="left", maintain_order="left")
    )
    key = (
        pl.when(source == "website")
        .then("url")
        .when(source.is_in(ARTICLES))
        .then(pl.coalesce("_single", "_owned"))
        .when(source == "osm_description")
        .then("_tag")
    )
    return found.select(*rows.columns, doc_key=key)


def unknown_sources(rows: pl.DataFrame) -> list[str]:
    """Sources of ``rows`` that ``doc_keys`` does not know: must be none."""
    known = {"website", *ARTICLES, "osm_description"}
    return sorted(set(rows["source"].unique()) - known)


# --- places of each row -------------------------------------------------------------------------------------


def reattach(
    rows: pl.DataFrame, docs: pl.DataFrame, shapes: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(every row, in order, with its places; the rows ``carried``, which keep their release polygons).

    ``docs`` is ``build.assemble.doc_meta``'s: per ``doc_key``, its ``META_COLUMNS``. Only those columns of a
    row change. ``doc_key`` itself is dropped. A row whose text has no polygon in the extracts is carried: the
    website upstream kept a few polygons no rule can reproduce. It takes its place from the first of them in
    ``shapes``, like any other row, because the place it had was measured another way.
    """
    indexed = rows.with_row_index("_row")
    columns = located(indexed.clear()).drop("doc_key").columns  # with ``country``, new since the release
    placed = indexed.drop(META_COLUMNS, strict=False).join(docs, on="doc_key").select(columns)
    first = indexed.join(docs.select("doc_key"), on="doc_key", how="anti").with_columns(
        polygon_id=pl.col("polygon_ids").list.first()
    )
    places = [c for c in META_COLUMNS if c != "polygon_ids"]
    carried = first.drop(places, strict=False).join(shapes.select("polygon_id", *places), on="polygon_id")
    carried = carried.select(columns)
    return pl.concat([placed, carried]).sort("_row").drop("_row"), carried.sort("_row").drop("_row")


# --- staging an extract, and the polygons and documents of all of them --------------------------------------


def stage(extracted: Mapping[extract.Source, pl.DataFrame], stem: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the candidate polygons of one extract, with ``source`` and ``stem``; its website links)."""
    candidates = [
        polygons(frame).with_columns(source=pl.lit(str(source)), stem=pl.lit(stem))
        for source, frame in extracted.items()
    ]
    return pl.concat(candidates), website_links(extracted[extract.Source.WEBSITE])


def places(candidates: pl.LazyFrame, links: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(one row per polygon, as ``build.assemble.pick_polygons``; each document's places).

    The smallest extract holding a polygon gives its region, as in every release (``assemble``). The
    geometries stay on disk: ``shapes`` reads them.
    """
    priority = region_priority(candidates.group_by("stem").agg(n=pl.len())).collect().lazy()
    kept = located(pick_polygons(candidates, priority).sort("region", "polygon_id").collect())
    return kept, doc_meta(links, kept.lazy()).collect()


def shapes(kept: pl.DataFrame, extra: pl.DataFrame, staged: Path) -> Iterator[pl.DataFrame]:
    """``polygons/shapes``, one region at a time: ``kept`` (``places``) with its geometry, and ``extra``.

    A polygon's region is the extract it was taken from, so its geometry is in that extract's file of
    ``staged``. ``extra`` rows (``carried_polygons``) bring their own.
    """
    for region in sorted({*kept["region"].unique(), *extra["region"].unique()}):
        parts = [extra.filter(region=region).select(SHAPE_COLUMNS)]
        if (rows := kept.filter(region=region)).height:
            on = ["polygon_id", "source"]
            geometries = pl.scan_parquet(staged / f"{region}{SUFFIX}.parquet").select(*on, "geometry")
            with_geometry = geometries.join(rows.lazy(), on=on).select(SHAPE_COLUMNS).collect()
            parts.insert(0, with_geometry)
        yield pl.concat(parts, how="vertical_relaxed").sort("polygon_id")


# --- what changed against the release -----------------------------------------------------------------------


def fingerprint(rows: pl.DataFrame) -> tuple[int, int]:
    """The number of rows and the sum of their hashes, over every column but the places.

    Two tables with the same rows, in any order, have the same one. The fingerprints of the parts of a table
    add up to the table's (``added``).
    """
    hashes = rows.select(sorted(c for c in rows.columns if c not in META_COLUMNS)).hash_rows()
    return rows.height, int(hashes.to_numpy().sum())


def added(prints: Iterable[tuple[int, int]]) -> tuple[int, int]:
    """The fingerprint of a table, from those of its parts."""
    prints = list(prints)
    return sum(rows for rows, _ in prints), sum(hashes for _, hashes in prints) % 2**64


def row_moves(before: pl.DataFrame, after: pl.DataFrame) -> pl.DataFrame:
    """Each row's source, whether its polygons and region changed, and how far its centroid moved (degrees).

    ``moved`` is null when its polygons changed.
    """
    old = before.select(
        "id", "source", *(pl.col(c).alias(f"old_{c}") for c in ["polygon_ids", "region", "lat", "lon"])
    )
    joined = after.select("id", "polygon_ids", "region", "lat", "lon").join(old, on="id")
    same = pl.col("polygon_ids") == pl.col("old_polygon_ids")
    moved = pl.max_horizontal(
        (pl.col("lat") - pl.col("old_lat")).abs(), (pl.col("lon") - pl.col("old_lon")).abs()
    )
    return joined.select(
        pl.col("source").cast(pl.Categorical),
        polygons_changed=~same,
        region_changed=pl.col("region") != pl.col("old_region"),
        moved=pl.when(same).then(moved),
    )


def row_changes(moves: pl.DataFrame) -> pl.DataFrame:
    """``row_moves`` per source: rows, how many changed polygons and region, how far the others moved."""
    return (
        moves.group_by(pl.col("source").cast(pl.String))
        .agg(
            rows=pl.len(),
            polygons_changed=pl.col("polygons_changed").sum(),
            region_changed=pl.col("region_changed").sum(),
            moved_p99=pl.col("moved").quantile(0.99),
            moved_max=pl.col("moved").max(),
        )
        .sort("source")
    )


def summed(changes: pl.DataFrame) -> pl.DataFrame:
    """``row_changes`` of several partitions, per source: counts summed, the farthest moves kept."""
    counts = pl.col("rows", "polygons_changed", "region_changed").sum()
    return changes.group_by("source").agg(counts, pl.col("moved_p99", "moved_max").max()).sort("source")


def polygon_changes(before: pl.Series, after: pl.Series) -> dict[str, int]:
    """How the set of ``polygon_id`` changed, and how much of it the area-id fix (#226) explains."""
    old, new = set(before.to_list()), set(after.to_list())
    gone, added = sorted(old - new), sorted(new - old)
    as_area = pl.Series(gone, dtype=pl.String).str.split("/").list.get(1).cast(pl.Int64)
    fixed = pl.select(area_polygon_id(pl.lit(as_area))).to_series()
    return {
        "before": len(old),
        "after": len(new),
        "gone": len(gone),
        "gone_were_area_ids": int(fixed.is_in(list(new)).sum()),
        "added": len(added),
        "added_were_area_ids": len(set(added) & set(fixed.to_list())),
    }


# --- Grid'5000 job: the Hub I/O around the functions above --------------------------------------------------

RELEASE = "v4.0.2"  # the release whose sentences v5.0 keeps
TEXTS = (  # what the build reads of texts/: the links, the keys of the documents, the facts
    "texts/osm/wiki_links/*",
    "texts/osm/descriptions/*",
    "texts/wikipedia/documents/*",
    "texts/wikivoyage/documents/*",
    f"{facts.FACTS}/*",
)


def _stage_extract(stem: str, work: Path, index: Path) -> None:
    """Extract, check and stage one Geofabrik extract into ``work/stage``; skip it if already staged.

    Each file is written beside its final name and renamed once whole, the links last: a job killed at any
    point leaves nothing that the next one takes as done.
    """
    polygons_out, links_out = work / "stage" / f"{stem}.parquet", work / "links" / f"{stem}.parquet"
    if links_out.exists():
        return
    pbf = hub.download(
        geofabrik.EXTRACTS, f"{stem}.osm.pbf", geofabrik.EXTRACTS_REVISION, work / "pbf" / stem
    )
    geofabrik.check([pbf], index)
    extracted = extract.extract_all(pbf)
    candidates, links = stage(extracted, stem)
    items = facts.items(list(extracted.values()))
    items_out = work / "items" / f"{stem}.parquet"
    for frame, path in ((candidates, polygons_out), (items, items_out), (links, links_out)):
        path.parent.mkdir(parents=True, exist_ok=True)
        parquet.save(path, frame)
    pbf.unlink()
    say(f"{stem}: {candidates.height:,} candidate polygons, {links.height:,} website links")


def _texts_links(texts: Path) -> tuple[pl.LazyFrame, Keys]:
    """(wiki and description links, the keys of the rows) from ``texts/``."""
    read = lambda table, columns: pl.read_parquet(texts / "texts" / table / "*.parquet", columns=columns)  # noqa: E731
    tags = read("osm/descriptions", ["description_identity", "osm_type", "osm_id", "sentences"])
    links = pl.concat(
        [wiki_links(read("osm/wiki_links", ["document_id", "polygon_id", "osm_id"])), description_links(tags)]
    )
    columns = ["document_id", "language", "project", "revision_id"]
    documents = pl.concat([read(f"{p}/documents", columns) for p in ARTICLES])
    return links.lazy(), Keys.of(permalinks(documents), description_ids(tags))


EXAMPLES = 5  # unplaced documents named per partition in the report


def unplaced_problem(name: str, unplaced: pl.DataFrame) -> str:
    """The report's line for carried rows: how many, and a few of their documents with their old places."""
    docs = (
        unplaced.group_by("url")
        .agg(pl.len(), pl.col("region", "polygon_ids").first())
        .sort("len", "url", descending=[True, False])
    )
    examples = "; ".join(f"{u} ({n} rows, {r}, {ids})" for u, n, r, ids in docs.head(EXAMPLES).iter_rows())
    return f"{name}: {unplaced.height:,} rows without places, in {docs.height:,} documents, e.g. {examples}"


def carried_polygons(carried: pl.DataFrame, kept: pl.DataFrame, release: pl.LazyFrame) -> pl.DataFrame:
    """The polygons of the ``release`` that ``carried`` rows name and the extracts did not give (``kept``)."""
    named = carried.select(polygon_id=pl.col("polygon_ids")).explode("polygon_id").unique()
    missing = named.join(kept.select("polygon_id"), on="polygon_id", how="anti")
    rows = release.join(missing.lazy(), on="polygon_id", how="semi").collect(engine="streaming")
    return located(measured(rows))


def polygon_places(files: Iterable[Path], kept: pl.DataFrame) -> pl.DataFrame:
    """The place of every polygon of ``kept``, and of those only the release has, in its shape ``files``.

    The latter are measured again from their geometry, one file in memory at a time.
    """
    ids = kept.lazy().select("polygon_id")
    parts = []
    for file in files:
        rows = pl.scan_parquet(file).join(ids, on="polygon_id", how="anti").collect(engine="streaming")
        parts.append(measured(rows).drop("geometry"))
    columns = ["polygon_id", *(c for c in META_COLUMNS if c != "polygon_ids")]
    return pl.concat(
        [kept.select(columns), located(pl.concat(parts)).select(columns)], how="vertical_relaxed"
    )


REBUILT = ("data/", "polygons/shapes/", f"{facts.FOLDER}/", f"{links.FOLDER}/")


def replaced(files: Iterable[str], adds: Mapping[str, object]) -> list[str]:
    """The files of ``files`` in the folders of the rebuild that ``adds`` does not write again."""
    return sorted(f for f in files if f.startswith(REBUILT) and f not in adds)


class SourceChanges(TypedDict):
    """What changed in the rows of one source: a row of ``summed``. Moves in degrees."""

    source: str
    rows: int
    polygons_changed: int
    region_changed: int
    moved_p99: float | None
    moved_max: float | None


class Carried(TypedDict):
    """The website rows that keep the polygons of the release."""

    rows: int
    documents: int
    polygons: int
    by_source: dict[str, int]


class Report(TypedDict):
    """``rebuild.json``: what changed against the release, and what stops the upload."""

    release: str
    pr: int
    rows: list[SourceChanges]
    polygons: dict[str, int]
    carried: Carried
    problems: list[str]


def rebuild_report(
    pr: int, done: list[tuple[list[str], pl.DataFrame]], old: pl.Series, new: pl.Series, carried: pl.DataFrame
) -> Report:
    """The rebuild's report: row and polygon changes against the release, carried rows, problems."""
    return {
        "release": RELEASE,
        "pr": pr,
        "rows": typed_rows(summed(pl.concat(changes for _, changes in done)), SourceChanges),
        "polygons": polygon_changes(old, new),
        "carried": {
            "rows": carried.height,
            "documents": carried["url"].n_unique(),
            "polygons": carried["polygon_ids"].explode().n_unique(),
            "by_source": dict(carried.group_by("source").len().sort("source").iter_rows()),
        },
        "problems": [problem for found, _ in done for problem in found],
    }


def stage_all(work: Path, workers: int, regions: Sequence[str] = ()) -> None:
    """Stage the extracts of ``regions`` (none: all 386), ``workers`` at a time, each in its own process."""
    index = hub.download(geofabrik.EXTRACTS, geofabrik.INDEX, geofabrik.EXTRACTS_REVISION, work)
    known = pl.read_csv(index)["file"].str.strip_suffix(".osm.pbf").to_list()
    stems = [f"{region}{SUFFIX}" for region in regions] or known
    if unknown := sorted(set(stems) - set(known)):
        raise CannotRunError(
            f"No such region: {', '.join(unknown)}.", f"Pick a name from {geofabrik.INDEX}, such as andorra."
        )
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(partial(_stage_extract, work=work, index=index), stems))


MERGED_ROWS = 500_000  # rows put in order at a time, whole regions: bounds the memory of ``_by_region``


def _by_region(spilled: Path, size: int = MERGED_ROWS) -> Iterator[pl.DataFrame]:
    """The rows of the files of ``spilled`` sorted by region, in frames of whole regions of ``size`` or so.

    Within a region, rows keep the order of the release, those with a shared permalink last.
    """
    rows = pl.scan_parquet(spilled / "*.parquet")
    regions = rows.group_by("region").len().sort("region").collect(engine="streaming")
    frame = (pl.col("len").cum_sum() - pl.col("len")) // size
    spans = regions.group_by(frame.alias("frame"), maintain_order=True).agg(
        first=pl.col("region").first(), last=pl.col("region").last()
    )
    for first, last in spans.select("first", "last").iter_rows():
        span = rows.filter(pl.col("region").is_between(pl.lit(first), pl.lit(last))).collect(
            engine="streaming"
        )
        yield span.sort("region", "_shared", "_row").drop("_shared", "_row")


@dataclass(frozen=True)
class Rewritten:
    """What rewriting a partition found: its problems, ``row_changes``, and the carried rows' places."""

    problems: list[str]
    changes: pl.DataFrame
    carried: pl.DataFrame


def rewrite(folder: Path, work: Path, keys: Keys, docs: pl.DataFrame, known: pl.DataFrame) -> Rewritten:
    """Write the release's partition ``folder`` (``data/<source>/<language>``) at its new places.

    ``docs`` and ``known`` give the places, of the documents and of the polygons (``reattach``).

    One file is in memory at a time. Its rows get their places and go to ``work/spilled``, then come back in
    order of region (``_by_region``) into the shards of ``work/out``.
    """
    name, files = str(Path("data", *folder.parts[-2:])), sorted(folder.glob("*.parquet"))
    spilled = work / "spilled"
    shutil.rmtree(spilled, ignore_errors=True)  # what a killed job left
    owned = keys.owned(pl.scan_parquet(files))
    shared = pl.col("url").is_in(keys.shared["url"].unique().implode()) & pl.col("source").is_in(ARTICLES)
    spilled.mkdir(parents=True)
    unknown, before, moves, carried, start, total = set(), [], [], [], 0, 0
    for file in files:
        rows = pl.read_parquet(file)
        placed, kept = reattach(doc_keys(rows, keys, owned), docs, known)
        unknown |= set(unknown_sources(rows))
        before.append(fingerprint(rows))
        moves.append(row_moves(rows, placed))
        carried.append(kept.select("source", "url", "region", "polygon_ids"))
        ordered = placed.with_row_index("_row", offset=start).with_columns(_shared=shared)
        parquet.save(spilled / file.name, ordered.sort("region"), row_group_size=ROW_GROUP_SIZE)
        start += rows.height
        total += placed.height
    after = []

    def frames() -> Iterator[pl.DataFrame]:
        for frame in _by_region(spilled):
            after.append(fingerprint(frame))
            yield frame

    write_stream(frames(), total, work / "out" / name, ROWS_PER_SHARD)
    shutil.rmtree(spilled)
    places = pl.concat(carried)
    stray = places.filter(pl.col("source") != "website")
    problems = [f"{name}: unknown sources {sorted(unknown)}"] * bool(unknown)
    problems += [unplaced_problem(name, stray)] * bool(stray.height)
    problems += [f"{name}: columns other than the places changed"] * (added(before) != added(after))
    say(f"{name}: {start:,} rows, {places.height:,} carried with their release polygons")
    return Rewritten(problems, row_changes(pl.concat(moves)), places)


def _upload(pr: int, out: Path) -> None:
    """Stage ``out`` in pull request ``pr``, deleting there the shards of the release it replaces."""
    adds = {str(p.relative_to(out)): p for p in sorted(out.rglob("*")) if p.is_file()}
    stale = replaced(hub.list_files(REPO, hub.pull_request_revision(REPO, pr)), adds)
    hub.commit_to_pr(
        REPO,
        pr,
        hub.operations(adds, stale),
        "v5.0: data/, polygons/ and texts/osm/ from the extracts",
    )


def build(pr: int, work: Path, texts: Path, release: Path) -> Report:
    """Write v5.0's ``data/``, ``polygons/`` and ``texts/osm/`` to ``work/out``, and return the report.

    ``work`` holds the staged extracts (``_stage_extract``), ``texts`` and ``release`` the downloaded files.
    """
    out = work / "out"
    parquet.reads((work / "links").glob("*.parquet"))  # each names the extracts it comes from
    text_links, keys = _texts_links(texts)
    tagged = pl.scan_parquet(work / "links" / "*.parquet")
    with log.stage("polygons kept and documents placed"):
        kept, docs = places(pl.scan_parquet(work / "stage" / "*.parquet"), pl.concat([tagged, text_links]))
    say(f"{kept.height:,} polygons, {docs.height:,} documents placed; rewriting data/")
    files = sorted((release / "polygons" / "shapes").glob("*.parquet"))
    known = polygon_places(files, kept)
    folders = sorted((release / "data").glob("*/*"))
    done = [
        rewrite(folder, work, keys, docs, known) for folder in counted(folders, "folders of data/ rewritten")
    ]
    carried = pl.concat(part.carried for part in done)
    with log.stage("the places of each text and the facts of each place written"):
        links.write(texts, tagged.collect(), carried, out)
        facts.write(texts, pl.read_parquet(work / "items" / "*.parquet").unique(), out)
    published = pl.scan_parquet(files)
    extra = carried_polygons(carried, kept, published)
    ids = pl.concat([kept["polygon_id"], extra["polygon_id"]])
    write_stream(
        counted(shapes(kept, extra, work / "stage"), "pieces of the polygon table"),
        len(ids),
        out / "polygons" / "shapes",
        POLYGONS_PER_SHARD,
        row_group_size=SHAPE_ROW_GROUP,
        geometry="geometry",
    )
    old = published.select("polygon_id").collect().to_series()
    report = rebuild_report(pr, [(part.problems, part.changes) for part in done], old, ids, carried)
    (out / "provenance" / "v5").mkdir(parents=True, exist_ok=True)
    save_text(out / "provenance" / "v5" / "rebuild.json", json.dumps(report, indent=2, default=str) + "\n")
    return report


def run(pr: int, work: Path, workers: int) -> Report:
    """Build ``data/``, ``polygons/`` and ``texts/osm/`` from the extracts and the texts of PR ``pr``.

    Nothing is uploaded unless every row of the release finds its text and its places, and every column but
    the places is unchanged. A website row whose page has no polygon in the extracts keeps its release
    polygons. Returns the report it also stages (``provenance/v5/rebuild.json``).
    """
    stage_all(work, workers)
    say("extracts staged; downloading texts/ and the release")
    texts = hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), work / "texts", list(TEXTS))
    release = hub.snapshot(
        REPO, hub.revision_of(REPO, RELEASE), work / "release", ["data/*", "polygons/shapes/*"]
    )
    say("texts/ and the release downloaded; reading links")
    report = build(pr, work, texts, release)
    if report["problems"]:
        raise SystemExit("v5.0 rebuild: " + "; ".join(report["problems"]))
    _upload(pr, work / "out")
    return report
