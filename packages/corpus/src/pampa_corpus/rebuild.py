"""The Corpus from the Geofabrik extracts and ``texts/`` (v5.0), with no ``sources/`` in between.

Up to v4.0.2 the build read its polygons and their links to texts from ``sources/``: three upstream datasets,
each with its own polygon table, id scheme and centroid. From v5.0 they come from one place:

* **polygons**: ``pampa-corpus extract`` on each Geofabrik extract, all three selections in one
  ``osmium export``.
  Every polygon gets its attributes by one rule (``places``), whichever source kept it.
* **links** from a text to its polygons: a website's URL is the polygon's own ``website`` or
  ``contact:website`` tag; an article's polygons are those its fetch resolved (``texts/osm/wiki_links``,
  OSM ids taken back from libosmium's area ids, #226); a description's polygon is the one whose tag it is
  (``texts/osm/descriptions``).
* **sentences** and everything the models gave them (labels, translations, vectors) are the release's own,
  keyed by row ``id``: they are not made again. ``doc_keys`` finds each row's text again, so that the row
  takes its places from the links above (``reattach``).

The sentences are kept as the release has them because they are not a function of ``texts/`` alone: v4.0
split the pages SaT had left whole and stripped Wikipedia's edit links (``pampa_corpus.leftovers``).
"""

import json
from collections.abc import Iterable, Mapping
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import shapely
from pampa_common.log import say

from pampa_corpus import extract, geofabrik, hub
from pampa_corpus.build.assemble import META_COLUMNS, doc_meta, pick_polygons, region_priority
from pampa_corpus.build.assemble import row_id as build_row_id
from pampa_corpus.build.pipeline import POLYGONS_PER_SHARD, ROWS_PER_SHARD
from pampa_corpus.build.release import REPO
from pampa_corpus.build.write import SHAPE_ROW_GROUP, write_stream
from pampa_corpus.normalize.osm import polygon_id, primary_tag
from pampa_corpus.normalize.regions import located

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


def area_polygon_id(area_id: pl.Expr) -> pl.Expr:
    """The ``polygon_id`` of a libosmium area id: 2 x a way's id, or 2 x a relation's id + 1 (#226)."""
    osm_type = pl.when(area_id % 2 == 0).then(pl.lit("way")).otherwise(pl.lit("relation"))
    return polygon_id(osm_type, area_id // 2)


def wiki_links(links: pl.DataFrame) -> pl.DataFrame:
    """(document, polygon) of ``texts/osm/wiki_links``, whose ``osm_id`` holds libosmium area ids."""
    return (
        links.select(doc_key="document_id", polygon_id=area_polygon_id(pl.col("osm_id")))
        .unique()
        .sort(LINK_COLUMNS)
    )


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


def _articles(rows: pl.DataFrame, wiki: pl.DataFrame) -> pl.DataFrame:
    """Article rows with their document; a permalink two documents share is settled by ``owners``."""
    joined = rows.join(wiki, on="url", how="left", maintain_order="left")  # pragma: no mutate (order)
    shared = pl.col("id").is_duplicated()
    ambiguous = joined.filter(shared)
    # Which of the rows of one id is kept does not matter: they differ only in doc_key, set just below.
    picked = ambiguous.drop("doc_key").unique("id", keep="first", maintain_order=True)  # pragma: no mutate
    picked = picked.join(owners(ambiguous), on="id", how="left", maintain_order="left")  # pragma: no mutate
    return pl.concat([joined.filter(~shared), picked.select(joined.columns)])


def doc_keys(rows: pl.DataFrame, wiki: pl.DataFrame, descriptions: pl.DataFrame) -> pl.DataFrame:
    """``rows`` of ``data/`` with the ``doc_key`` of their text; a row whose text is not found has none.

    A website row's text is its ``url``; an article's, the document of its permalink (``permalinks``); a
    description's, the one whose sentence has its ``id`` (``description_ids``).
    """
    website = rows.filter(pl.col("source") == "website").with_columns(doc_key="url")
    articles = _articles(rows.filter(pl.col("source").is_in(["wikipedia", "wikivoyage"])), wiki)
    tags = rows.filter(pl.col("source") == "osm_description").join(descriptions, on="id", how="left")
    return pl.concat([website, articles, tags])


def unknown_sources(rows: pl.DataFrame) -> list[str]:
    """Sources of ``rows`` that ``doc_keys`` does not know: must be none."""
    known = {"website", "wikipedia", "wikivoyage", "osm_description"}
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
    columns = [c for c in rows.columns if c != "doc_key"]
    indexed = rows.with_row_index("_row")
    placed = indexed.drop(META_COLUMNS).join(docs, on="doc_key")
    first = indexed.join(docs.select("doc_key"), on="doc_key", how="anti").with_columns(
        polygon_id=pl.col("polygon_ids").list.first()
    )
    places = [c for c in META_COLUMNS if c != "polygon_ids"]
    carried = first.drop(places).join(shapes.select("polygon_id", *places), on="polygon_id")
    every = pl.concat([placed.select("_row", *columns), carried.select("_row", *columns)]).sort("_row")
    return every.select(columns), carried.sort("_row").select(columns)


# --- staging an extract, and the polygons and documents of all of them --------------------------------------


def stage(extracted: Mapping[extract.Source, pl.DataFrame], stem: str) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(the candidate polygons of one extract, with ``source`` and ``stem``; its website links)."""
    candidates = [
        polygons(frame).with_columns(source=pl.lit(str(source)), stem=pl.lit(stem))
        for source, frame in extracted.items()
    ]
    return pl.concat(candidates), website_links(extracted[extract.Source.WEBSITE])


def places(candidates: pl.LazyFrame, links: pl.LazyFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(one row per polygon, as ``build.assemble.POLYGON_COLUMNS``; each document's places).

    The smallest extract holding a polygon gives its region, as in every release (``assemble``).
    """
    priority = region_priority(candidates.group_by("stem").agg(n=pl.len())).collect().lazy()
    kept = located(pick_polygons(candidates, priority).sort("region", "polygon_id").collect())
    return kept, doc_meta(links, kept.lazy()).collect()


# --- what changed against the release -----------------------------------------------------------------------


def unchanged(before: pl.DataFrame, after: pl.DataFrame) -> bool:
    """Whether every column but the places is the same, row for row by ``id``."""
    columns = sorted(c for c in before.columns if c not in META_COLUMNS)
    old = before.select(columns).sort("id")
    new = after.select(columns).sort("id")
    return old.height == new.height and bool((old.hash_rows() == new.hash_rows()).all())


def row_changes(before: pl.DataFrame, after: pl.DataFrame) -> pl.DataFrame:
    """Per source: rows, and how many changed polygons, region, and how far their centroid moved (degrees)."""
    old = before.select(
        "id", "source", *(pl.col(c).alias(f"old_{c}") for c in ["polygon_ids", "region", "lat", "lon"])
    )
    joined = after.select("id", "polygon_ids", "region", "lat", "lon").join(old, on="id")
    same = pl.col("polygon_ids") == pl.col("old_polygon_ids")
    moved = pl.max_horizontal(
        (pl.col("lat") - pl.col("old_lat")).abs(), (pl.col("lon") - pl.col("old_lon")).abs()
    )
    return (
        joined.group_by("source")
        .agg(
            rows=pl.len(),
            polygons_changed=(~same).sum(),
            region_changed=(pl.col("region") != pl.col("old_region")).sum(),
            moved_p99=moved.filter(same).quantile(0.99),
            moved_max=moved.filter(same).max(),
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
TEXTS = (  # what the build reads of texts/: the links and the keys of the documents
    "texts/osm/wiki_links/*",
    "texts/osm/descriptions/*",
    "texts/wikipedia/documents/*",
    "texts/wikivoyage/documents/*",
)


def _stage_extract(stem: str, work: Path, index: Path) -> None:  # pragma: no cover
    """Extract, check and stage one Geofabrik extract into ``work/stage``; skip it if already staged."""
    polygons_out, links_out = work / "stage" / f"{stem}.parquet", work / "links" / f"{stem}.parquet"
    if links_out.exists():
        return
    pbf = hub.download(
        geofabrik.EXTRACTS, f"{stem}.osm.pbf", geofabrik.EXTRACTS_REVISION, work / "pbf" / stem
    )
    geofabrik.check([pbf], index)
    candidates, links = stage(extract.extract_all(pbf), stem)
    polygons_out.parent.mkdir(parents=True, exist_ok=True)
    links_out.parent.mkdir(parents=True, exist_ok=True)
    candidates.write_parquet(polygons_out)
    links.write_parquet(links_out)
    pbf.unlink()
    say(f"{stem}: {candidates.height:,} candidate polygons, {links.height:,} website links")


def _texts_links(texts: Path) -> tuple[pl.LazyFrame, pl.DataFrame, pl.DataFrame]:  # pragma: no cover
    """(wiki and description links, permalink keys, description ids) from ``texts/``."""
    read = lambda table, columns: pl.read_parquet(texts / "texts" / table / "*.parquet", columns=columns)  # noqa: E731
    tags = read("osm/descriptions", ["description_identity", "osm_type", "osm_id", "sentences"])
    links = pl.concat(
        [wiki_links(read("osm/wiki_links", ["document_id", "osm_id"])), description_links(tags)]
    )
    columns = ["document_id", "language", "project", "revision_id"]
    documents = pl.concat([read(f"{p}/documents", columns) for p in ("wikipedia", "wikivoyage")])
    ids = description_ids(tags)
    return links.lazy(), permalinks(documents), ids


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


def carried_polygons(carried: pl.DataFrame, kept: pl.DataFrame, release: pl.DataFrame) -> pl.DataFrame:
    """The polygons of the ``release`` that ``carried`` rows name and the extracts did not give (``kept``)."""
    named = carried.select(polygon_id=pl.col("polygon_ids")).explode("polygon_id").unique()
    missing = named.join(kept.select("polygon_id"), on="polygon_id", how="anti")
    return release.join(missing, on="polygon_id", how="semi").select(kept.columns)


def replaced(files: Iterable[str], adds: Mapping[str, object]) -> list[str]:
    """The ``data/`` and ``polygons/shapes/`` files of ``files`` that ``adds`` does not write again."""
    return sorted(f for f in files if f.startswith(("data/", "polygons/shapes/")) and f not in adds)


def rebuild_report(
    pr: int, done: list[tuple[list[str], pl.DataFrame]], old: pl.Series, new: pl.Series, carried: pl.DataFrame
) -> dict[str, Any]:
    """The rebuild's report: row and polygon changes against the release, carried rows, problems."""
    return {
        "release": RELEASE,
        "pr": pr,
        "rows": summed(pl.concat(changes for _, changes in done)).to_dicts(),
        "polygons": polygon_changes(old, new),
        "carried": {
            "rows": carried.height,
            "documents": carried["url"].n_unique(),
            "polygons": carried["polygon_ids"].explode().n_unique(),
            "by_source": dict(carried.group_by("source").len().sort("source").iter_rows()),
        },
        "problems": [problem for found, _ in done for problem in found],
    }


def _stage_all(work: Path, workers: int) -> None:  # pragma: no cover
    """Stage the 386 extracts, ``workers`` at a time, each in its own process."""
    index = hub.download(geofabrik.EXTRACTS, geofabrik.INDEX, geofabrik.EXTRACTS_REVISION, work)
    stems = sorted(pl.read_csv(index)["file"].str.strip_suffix(".osm.pbf").to_list())
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        list(pool.map(partial(_stage_extract, work=work, index=index), stems))


def _partition(
    folder: Path,
    release: Path,
    keys: tuple[pl.DataFrame, pl.DataFrame],
    places: tuple[pl.DataFrame, pl.DataFrame],
    out: Path,
) -> tuple[list[str], pl.DataFrame, pl.DataFrame]:  # pragma: no cover
    """Write one ``data/<source>/<language>/`` with its new places; return its problems, changes, carried."""
    name = folder.relative_to(release)
    before = located(pl.read_parquet(folder / "*.parquet"))
    placed, carried = reattach(doc_keys(before, *keys), *places)
    stray = carried.filter(pl.col("source") != "website")
    problems = [f"{name}: unknown sources {unknown_sources(before)}"] * bool(unknown_sources(before))
    problems += [unplaced_problem(str(name), stray)] * bool(stray.height)
    problems += [f"{name}: columns other than the places changed"] * (not unchanged(before, placed))
    write_stream([placed.sort("region", maintain_order=True)], placed.height, out / name, ROWS_PER_SHARD)
    say(f"{name}: {before.height:,} rows, {carried.height:,} carried with their release polygons")
    return problems, row_changes(before, placed), carried.select("source", "url", "region", "polygon_ids")


def _upload(pr: int, out: Path) -> None:  # pragma: no cover
    """Stage ``out`` in pull request ``pr``, deleting there the shards of the release it replaces."""
    adds = {str(p.relative_to(out)): p for p in sorted(out.rglob("*")) if p.is_file()}
    stale = replaced(hub.list_files(REPO, hub.pull_request_revision(REPO, pr)), adds)
    hub.commit_to_pr(
        REPO, pr, hub.operations(adds, stale), "v5.0: data/ and polygons/shapes/ from the extracts"
    )


def run(pr: int, work: Path, workers: int) -> dict[str, Any]:  # pragma: no cover
    """Build v5.0's ``data/`` and ``polygons/shapes/`` from the extracts and ``texts/`` of PR ``pr``.

    Nothing is uploaded unless every row of the release finds its text and its places, and every column but
    the places is unchanged. A website row whose page has no polygon in the extracts keeps its release
    polygons. Returns the report it also stages (``provenance/v5/rebuild.json``).
    """
    _stage_all(work, workers)
    say("extracts staged; downloading texts/ and the release")
    texts = hub.snapshot(REPO, hub.pull_request_revision(REPO, pr), work / "texts", list(TEXTS))
    release = hub.snapshot(
        REPO, hub.revision_of(REPO, RELEASE), work / "release", ["data/*", "polygons/shapes/*"]
    )
    say("texts/ and the release downloaded; reading links")
    text_links, wiki, descriptions = _texts_links(texts)
    links = pl.concat([pl.scan_parquet(work / "links" / "*.parquet"), text_links])
    kept, docs = places(pl.scan_parquet(work / "stage" / "*.parquet"), links)
    say(f"{kept.height:,} polygons, {docs.height:,} documents placed; rewriting data/")
    out = work / "out"
    shapes = located(measured(pl.read_parquet(release / "polygons" / "shapes" / "*.parquet")))
    gone = shapes.join(kept, on="polygon_id", how="anti").select(kept.columns)
    known = pl.concat([kept, gone], how="vertical_relaxed").drop("geometry")
    parts = [
        _partition(f, release, (wiki, descriptions), (docs, known), out)
        for f in sorted((release / "data").glob("*/*"))
    ]
    done = [(problems, changes) for problems, changes, _ in parts]
    carried = pl.concat(c for _, _, c in parts)
    extra = carried_polygons(carried, kept, shapes)
    kept = pl.concat([kept, extra], how="vertical_relaxed").sort("region", "polygon_id")
    write_stream(
        [kept],
        kept.height,
        out / "polygons" / "shapes",
        POLYGONS_PER_SHARD,
        row_group_size=SHAPE_ROW_GROUP,
        geometry="geometry",
    )
    report = rebuild_report(pr, done, shapes["polygon_id"], kept["polygon_id"], carried)
    (out / "provenance" / "v5").mkdir(parents=True, exist_ok=True)
    (out / "provenance" / "v5" / "rebuild.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    if report["problems"]:
        raise SystemExit("v5.0 rebuild: " + "; ".join(report["problems"]))
    _upload(pr, out)
    return report
