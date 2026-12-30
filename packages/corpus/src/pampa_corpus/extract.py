"""Which OSM polygons each upstream dataset kept: the first step of the Corpus, from a Geofabrik extract.

The three upstream datasets (``sources/``) were built by three repositories, now archived and private. Their
code is kept as git bundles in the Corpus dataset at tag v4.0.2, under ``provenance/code/``, and each rule
below names the file and function it reproduces there. They all start from libosmium's areas: closed ways that
are not ``area=no`` and relations of ``type=multipolygon`` or ``type=boundary``, when libosmium can assemble
them (an open way, a ring of fewer than three distinct nodes, a self-intersecting ring are not areas), which
is what ``geofabrik.export_command`` writes. A source then keeps a polygon when its tag rule (``description``,
``website`` or ``wiki``, on the tags) and its shape rule (on the OSM type and the geometry) both hold. A
geometry that does not decode, has no area or has a ring wider than half the globe is dropped by every source.

    pampa-corpus extract --source website albania-latest.osm.pbf website/albania-latest.parquet

Two quirks of the upstream runs are reproduced, because they decided which polygons were published:

- website: no relation. Its pyosmium handler recorded candidates in ``way``/``relation`` callbacks and kept
  an area only if its candidate was already recorded, but libosmium builds a relation's area while it reads
  the member ways, before the relation callback.
- wiki: a relation only with two or more outer rings. Its handler typed an area with ``is_multipolygon()``
  (more than one outer ring), not ``from_way()``, and dropped the other relations as neither type.

Not reproduced, because the export cannot see them: the website handler also dropped a way closed only by
location (its last node is another node at the first node's place: ``_is_closed_way``), and a way whose area
pyosmium delivered before the way callback (way 669648295 of the 994 in Albania).

``RULES`` are these published rules, and the default. ``SHARED_RULES`` are those of the next version (ADR
0007): every source keeps the same objects, closed ways and relations, without ``BORDERS``.
Only the tag that a source reads still differs. ``compare`` counts what they change in one extract:

    pampa-corpus extract-compare luxembourg-latest.osm.pbf

``extract`` writes OSM ids. The wiki polygons on the Hub carry libosmium's area ids instead (2 x the way id,
2 x the relation id + 1): their run predates the bundle's switch from ``Area.id`` to ``Area.orig_id()``.
"""

import json
import re
from collections.abc import Callable, Hashable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
from urllib.parse import ParseResult, unquote, urlparse

import polars as pl
import shapely
from pampa_common import parquet
from pampa_common.log import counted

from pampa_corpus import geofabrik
from pampa_corpus.defaults import Source

# What ``extract`` writes: the polygon table of the ``sources/`` adapters, the geometry as 2D WKB.
SCHEMA = {
    "osm_type": geofabrik.OSM_TYPE,
    "osm_id": pl.Int64,
    "name": pl.String,
    "tags": pl.String,  # JSON object
    "geometry": pl.Binary,
}

Tags = Mapping[str, str]


# --- the tag rules ---------------------------------------------------------------------------------------


_DESCRIPTION = re.compile(r"description(:.+)?", re.DOTALL)


def description(tags: Tags) -> bool:
    """A non-blank ``description`` or ``description:<suffix>`` (any suffix).

    ``provenance/code/osm-polygon-description-tag.bundle``: ``dataset/transform.py``
    ``early_rejection_reason`` and ``descriptions_from_tags`` (blank: ``dataset/text.py``
    ``is_nonempty_text``, Python's ``str.strip``).
    """
    return any(value.strip() for key, value in tags.items() if _DESCRIPTION.fullmatch(key))


# Blank for the website repository: Unicode whitespace and these invisible characters only.
_VISIBLE = re.compile(r"[^\s\u00a0\u200b\u200c\u200d\u2060\ufeff]")


def website(tags: Tags) -> bool:
    """A non-blank ``website`` or ``contact:website``.

    ``provenance/code/osm-polygon-website-tag.bundle``: ``domain/tags.py`` ``has_any_website`` (blank:
    ``normalize_value``). Its handler also read polygons with only a ``wikidata`` tag, but published only
    those with a website (``pipeline/extraction_handler.py`` ``_build_public_result``).
    """
    return any(_VISIBLE.search(tags.get(key, "")) for key in ("website", "contact:website"))


_QID = re.compile(r"Q[1-9]\d*")
_LANGUAGE = re.compile(r"[a-z]{2,3}(?:-[a-z0-9]{2,8})*", re.IGNORECASE)


def wiki(tags: Tags) -> bool:
    """Valid Wikidata ids, or a valid reference to a Wikipedia page (the V2 dataset the Corpus reads).

    ``provenance/code/osm-polygon-wikidata-only.bundle``: ``v2/extractor.py`` ``candidate_to_v2_row``,
    with ``domain/wikidata_qids.py`` ``qids_from_osm_tag`` (every ``;``-separated part a QID) and
    ``v2/wikipedia_tags.py`` ``parse_wikipedia_tags`` (``wikipedia=<lang>:<title>``,
    ``wikipedia:<lang>=<title>``, or a ``https://<lang>.wikipedia.org/wiki/<title>`` URL). Those imply the
    reader's filter, ``io/pbf_reader.py`` ``_has_relevant_tag`` (``include_wikipedia_tagged``).
    """
    return bool(wikidata_ids(tags) or wikipedia_pages(tags))


def wikidata_ids(tags: Tags) -> list[str]:
    """The Wikidata ids of the ``wikidata`` tag: none when one of its parts is not an id."""
    qids = [part.strip() for part in tags.get("wikidata", "").split(";")]
    return qids if all(_QID.fullmatch(qid) for qid in qids) else []


def wikipedia_pages(tags: Tags) -> list[tuple[str, str]]:
    """The language and the title of each valid reference to a Wikipedia page."""
    return [page for key, value in tags.items() for page in _wikipedia(key, value)]


def _language(text: str) -> str | None:
    code = text.strip().replace("_", "-").lower()
    return code if _LANGUAGE.fullmatch(code) else None


def _wikipedia(key: str, value: str) -> list[tuple[str, str]]:
    """The valid references among the parts of a ``wikipedia`` or ``wikipedia:<lang>`` tag."""
    if key == "wikipedia":
        return _references(None, value)
    language = _language(key.removeprefix("wikipedia:"))
    return _references(language, value) if key.startswith("wikipedia:") and language else []


def _references(language: str | None, value: str) -> list[tuple[str, str]]:
    found = (_reference(language, part.strip()) for part in value.split(";"))
    return [page for page in found if page]


def _reference(language: str | None, value: str) -> tuple[str, str] | None:
    """``_normalize_value``: a Wikipedia URL in the key's language, else a title."""
    if not value:
        return None
    if (url := _url_language(value)) is not None:
        title = _parsed(value).path.removeprefix("/wiki/")
        return (url, _spaced(title)) if language in {None, url} else None
    return _title(language, value)


def _title(language: str | None, value: str) -> tuple[str, str] | None:
    """``_normalize_title_reference``: a non-blank title, after a language prefix unless the key has one."""
    if language is None:
        prefix, _, value = value.partition(":")
        language = _language(prefix)
    title = _spaced(value)
    return (language, title) if language and title and not title.startswith(":") else None


def _spaced(title: str) -> str:
    """A title as an address or a tag writes it, with its spaces and letters."""
    return unquote(title).replace("_", " ").strip()


def _parsed(url: str) -> ParseResult:
    """The parts of a URL, all empty when it cannot be read: a "[" that opens no IPv6 address."""
    try:
        return urlparse(url)
    except ValueError:
        return urlparse("")


def _url_language(value: str) -> str | None:
    """``_from_url``: the language of a ``https://<lang>[.m].wikipedia.org/wiki/...`` URL."""
    url = _parsed(value)
    host = (url.hostname or "").lower()
    if not url.scheme or not host.endswith(".wikipedia.org") or not url.path.startswith("/wiki/"):
        return None
    return _language(host.removesuffix(".wikipedia.org").removesuffix(".m"))


# --- the shape rules -------------------------------------------------------------------------------------


HALF_TURN = 180  # degrees of longitude


def across_antimeridian(geometry: shapely.Geometry) -> bool:
    """Whether a ring of ``geometry`` spans more than half the globe: one that OpenStreetMap did not split."""
    lon = shapely.get_coordinates(geometry)[:, 0]
    if lon.max(initial=-HALF_TURN) - lon.min(initial=HALF_TURN) <= HALF_TURN:  # nearly every one, and quick
        return False
    rings = shapely.get_rings(shapely.get_parts(geometry))
    west, _, east, _ = shapely.bounds(rings).T
    return bool((east - west > HALF_TURN).any())


def repaired(geometry: shapely.Geometry) -> shapely.Geometry:
    """``geometry`` when it is valid, else the polygons its lines enclose: empty when they enclose none."""
    if geometry.is_valid:
        return geometry
    parts = shapely.get_parts(shapely.get_parts(shapely.make_valid(geometry)))
    return shapely.multipolygons(parts[shapely.get_type_id(parts) == shapely.GeometryType.POLYGON])


def description_shape(_osm_type: str, geometry: shapely.Geometry) -> bool:
    """A valid, non-empty polygon (its geodesic area is then positive).

    ``provenance/code/osm-polygon-description-tag.bundle``: ``dataset/transform.py`` ``_decode_polygon``.
    """
    polygonal = isinstance(geometry, shapely.Polygon | shapely.MultiPolygon)
    return polygonal and not geometry.is_empty and bool(geometry.is_valid)


def website_shape(osm_type: str, geometry: shapely.Geometry) -> bool:
    """A way (see the module's notes), not empty once repaired.

    ``provenance/code/osm-polygon-website-tag.bundle``: ``pipeline/extraction_handler.py``
    ``_ExtractionHandler.area`` (relations never had a candidate yet), and ``domain/geometry.py``
    ``_repair_geometry`` (an invalid geometry is repaired with ``buffer(0)``). Its ``_check_antimeridian`` (a
    ring spanning more than 180 degrees of longitude) is ``Rule.keeps``'s, for every source.
    """
    if osm_type != "way" or geometry.is_empty:
        return False
    return bool(geometry.is_valid) or not geometry.buffer(0).is_empty


def wiki_shape(osm_type: str, geometry: shapely.Geometry) -> bool:
    """A way, or a relation of two or more outer rings (see the module's notes).

    ``provenance/code/osm-polygon-wikidata-only.bundle``: ``io/pbf_reader.py`` ``_area_osm_type``.
    """
    return osm_type == "way" or int(shapely.get_num_geometries(geometry)) > 1


def shared_shape(_osm_type: str, geometry: shapely.Geometry) -> bool:
    """A polygon or a multipolygon, whatever its OSM type and its number of rings."""
    return isinstance(geometry, shapely.Polygon | shapely.MultiPolygon) and not geometry.is_empty


# --- the driver ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Rule:
    """A source's tag rule and shape rule, with a text every kept polygon's tags JSON contains."""

    tags: Callable[[Tags], bool]
    shape: Callable[[str, shapely.Geometry], bool]
    marker: str  # skips decoding the tags of most polygons

    def keeps(self, osm_type: str, tags: Tags, geometry: shapely.Geometry | None) -> bool:
        """Whether the source kept this polygon; a geometry that did not decode is ``None``."""
        if geometry is None or not self.tags(tags) or not self.shape(osm_type, geometry):
            return False
        return not repaired(geometry).is_empty and not across_antimeridian(geometry)


RULES: dict[Source, Rule] = {
    Source.DESCRIPTION: Rule(description, description_shape, '"description'),
    Source.WEBSITE: Rule(website, website_shape, 'website"'),
    Source.WIKI: Rule(wiki, wiki_shape, '"wiki'),
}


# Boundaries whose text says little of the land: countries, regions and towns, land registry areas, and the
# areas of local authorities.
BORDERS = frozenset({"administrative", "cadastral", "local_authority"})


def _no_border(tagged: Callable[[Tags], bool]) -> Callable[[Tags], bool]:
    """The tag rule ``tagged``, without ``BORDERS``."""
    return lambda tags: tags.get("boundary") not in BORDERS and tagged(tags)


SHARED_RULES: dict[Source, Rule] = {
    source: Rule(_no_border(rule.tags), shared_shape, rule.marker) for source, rule in RULES.items()
}


def select(polygons: pl.DataFrame, rule: Rule) -> pl.DataFrame:
    """The polygons of ``geofabrik.rows`` that ``rule`` keeps, as ``SCHEMA``."""
    polygons = polygons.filter(pl.col("tags").str.contains(rule.marker, literal=True))
    tags = [json.loads(text) for text in polygons["tags"]]
    geometries = shapely.from_wkb(polygons["wkb"].to_numpy(), on_invalid="ignore")
    kept = [rule.keeps(*polygon) for polygon in zip(polygons["osm_type"], tags, geometries, strict=True)]
    return polygons.select(
        "osm_type",
        "osm_id",
        name=pl.Series([tagged.get("name") for tagged in tags], dtype=pl.String),
        tags="tags",
        geometry=pl.Series(shapely.to_wkb(geometries), dtype=pl.Binary),
    ).filter(pl.Series(kept, dtype=pl.Boolean))


def _read[Key: Hashable](pbf: Path, rules: Mapping[Key, Rule]) -> dict[Key, pl.DataFrame]:
    """The polygons of ``pbf`` each rule keeps, as ``SCHEMA``, from one ``osmium export``."""
    frames = {key: [pl.DataFrame(schema=SCHEMA)] for key in rules}
    for chunk in counted(geofabrik.export(pbf), f"pieces of {pbf.name} read"):
        polygons = geofabrik.rows(chunk)
        for key, rule in rules.items():
            frames[key].append(select(polygons, rule))
    return {key: pl.concat(parts) for key, parts in frames.items()}


def extract_all(pbf: Path, rules: Mapping[Source, Rule] = RULES) -> dict[Source, pl.DataFrame]:
    """The polygons of ``pbf`` each source keeps with ``rules``: the published ones, or ``SHARED_RULES``."""
    return _read(pbf, rules)


def extract(pbf: Path, source: Source, out: Path) -> int:
    """Write the polygons of ``pbf`` that ``source`` kept to ``out`` (Parquet); return how many."""
    polygons = extract_all(pbf)[source]
    out.parent.mkdir(parents=True, exist_ok=True)
    parquet.save(out, polygons)
    return polygons.height


class Change(NamedTuple):
    """How many polygons a source has with each rule, and those that only one of the two keeps."""

    source: Source
    published: int
    shared: int
    gained: int
    lost: int


def _both(pbf: Path) -> dict[Source, tuple[pl.DataFrame, pl.DataFrame]]:
    """The polygons of ``pbf`` each source keeps with the published rule, and with the shared one."""
    rules = {
        (source, rules is SHARED_RULES): rules[source] for rules in (RULES, SHARED_RULES) for source in Source
    }
    kept = _read(pbf, rules)
    return {source: (kept[source, False], kept[source, True]) for source in Source}


def _without(polygons: pl.DataFrame, others: pl.DataFrame) -> pl.DataFrame:
    return polygons.join(others, on=["osm_type", "osm_id"], how="anti", maintain_order="left")


def compare(pbf: Path) -> list[Change]:
    """What the shared rules change in ``pbf`` for each source."""
    return [
        Change(source, old.height, new.height, _without(new, old).height, _without(old, new).height)
        for source, (old, new) in _both(pbf).items()
    ]


def gained(pbf: Path) -> dict[Source, pl.DataFrame]:
    """The polygons of ``pbf`` that a source keeps only with the shared rule, as ``SCHEMA``."""
    return {source: _without(new, old) for source, (old, new) in _both(pbf).items()}
