"""The new rows of ``texts/`` and ``polygons/shapes``: every new sentence has its text and its polygons.

Each table gets one more file. The published files are not read again: only the numbers in their names change
(``build.rewrite.layout``). A column that the new command has no value for stays empty.
"""

from collections.abc import Mapping
from pathlib import Path
from urllib.parse import unquote

import polars as pl
import pyarrow.dataset as ds
from pampa_common import clock, remote
from pampa_common.digest import sha256_text

from pampa_corpus import hub, rebuild
from pampa_corpus.build.assemble import POLYGON_COLUMNS
from pampa_corpus.build.release import REPO
from pampa_corpus.build.rewrite import Layout, layout
from pampa_corpus.build.write import SHAPE_ROW_GROUP, write_stream, write_table
from pampa_corpus.grow import stored
from pampa_corpus.grow.wiki import DOCUMENT
from pampa_corpus.normalize.regions import SUFFIX

SHAPES = "polygons/shapes"
LICENSE = "CC BY-SA 4.0"  # as the published articles write it


def shapes(candidates: pl.DataFrame, places: pl.DataFrame) -> pl.DataFrame:
    """The new polygons, with the place that ``find.places`` gave them and their outline."""
    outlines = candidates.select("polygon_id", "source", "geometry")
    return places.join(outlines, on=["polygon_id", "source"]).select(POLYGON_COLUMNS).sort("polygon_id")


def pages(polygons: pl.DataFrame, read: pl.DataFrame, sentences: pl.DataFrame) -> pl.DataFrame:
    """``texts/website/pages``: a page for each tag that names it, with the language of its sentences.

    ``read`` has the pages with a text only.
    """
    named = [
        polygons.select(
            url=pl.col("tags").str.json_path_match(f'$["{tag}"]'), field=pl.lit(tag.replace(":", "_"))
        )
        for tag in rebuild.WEBSITE_TAGS
    ]
    languages = sentences.filter(source="website").select("url", "language").unique()
    rows = pl.concat(named).unique().join(read.with_columns(text_status=pl.lit("success")), on="url")
    return rows.join(languages, on="url", how="left").sort("url", "field")


def _hashes(texts: pl.Series) -> pl.Series:
    return pl.Series([sha256_text(text) for text in texts], dtype=pl.String)


def _sized(rows: pl.DataFrame, text: str, prefix: str) -> pl.DataFrame:
    """``rows`` with the size, the hash, the site and the licence of its column ``text``."""
    size = pl.col(text).str.len_chars()
    return rows.with_columns(
        _hashes(rows[text]).alias("content_hash"),
        size.alias(f"{prefix}_chars"),
        pl.col(text).str.count_matches(r"\S+").alias(f"{prefix}_words"),
        (size // 4).alias(f"{prefix}_tokens_estimate"),
        site=pl.col("language").str.replace_all("-", "_")
        + pl.col("project").replace_strict({"wikipedia": "wiki", "wikivoyage": "wikivoyage"}),
        license=pl.lit(LICENSE),
    )


def documents(sections: pl.DataFrame) -> pl.DataFrame:
    """``texts/<wiki>/documents``: the articles of ``sections`` (``wiki.articles``), whole."""
    texts = sections.sort("document_id", "section_index").group_by(
        [*DOCUMENT, "page_url"], maintain_order=True
    )
    rows = texts.agg(full_text=pl.col("text").str.join(" "))
    titles = [unquote(url.partition("/wiki/")[2]).replace("_", " ") for url in rows["page_url"]]
    rows = rows.with_columns(
        url="page_url",
        title=pl.Series(titles, dtype=pl.String),
        full_text_format=pl.lit("plain_text"),
        retrieved_at=pl.lit(clock.now().strftime("%Y-%m-%dT%H:%M:%SZ")),
        source_api=pl.lit("page"),
        fetch_status=pl.lit("ok"),
        attribution=pl.format(
            'Text from {} article "{}" ({}.{}.org), contributors, revision {}, CC BY-SA.',
            pl.col("project").str.to_titlecase(),
            pl.Series(titles, dtype=pl.String),
            "language",
            "project",
            "revision_id",
        ),
    )
    return _sized(rows, "full_text", "article_length")


def sections(read: pl.DataFrame) -> pl.DataFrame:
    """``texts/<wiki>/sections``: the sections that ``wiki.articles`` read."""
    keys = read.select(pl.concat_str("document_id", "section_index", "heading", separator="\x1f")).to_series()
    return _sized(read.with_columns(section_id=_hashes(keys)), "text", "text_length")


def website_links(links: pl.DataFrame) -> pl.DataFrame:
    """``texts/osm/website_links``: the polygons that are tagged with each new address."""
    return links.select("polygon_id", url="doc_key").unique().sort("url", "polygon_id")


def wiki_links(links: pl.DataFrame, read: pl.DataFrame, region: str) -> pl.DataFrame:
    """``texts/osm/wiki_links``: the polygons of each article."""
    osm = pl.col("polygon_id").str.split_exact("/", 1).struct
    rows = links.rename({"doc_key": "document_id"}).join(read.select(DOCUMENT).unique(), on="document_id")
    return rows.with_columns(
        osm_type=osm.field("field_0"),
        osm_id=osm.field("field_1").cast(pl.Int64),
        region=pl.lit(region),
        source_pbf=pl.lit(f"{region}{SUFFIX}.osm.pbf"),
    ).sort("polygon_id", "document_id")


def layouts(published: frozenset[str], folders: list[str]) -> dict[str, Layout]:
    """How the files of each of ``folders`` change when one is added."""
    return {
        folder: layout(folder, sorted(f for f in published if f.startswith(f"{folder}/")), set(), 1)
        for folder in folders
    }


def of_articles(links: pl.DataFrame, read: pl.DataFrame, region: str) -> dict[str, pl.DataFrame]:
    """The new rows of each table of ``texts/`` about articles, given what ``wiki.articles`` found."""
    found = {"texts/osm/wiki_links": wiki_links(links, read, region)}
    for project in rebuild.ARTICLES:
        some = read.filter(project=project)
        found[f"texts/{project}/documents"] = documents(some)
        found[f"texts/{project}/sections"] = sections(some)
    return found


def _as_published(rows: pl.DataFrame, folder: str, rev: hub.Revision) -> pl.DataFrame:
    """``rows`` with the columns and the types of the published table in ``folder``."""
    first = stored.files_of(rev, f"{folder}/")[0]
    columns = pl.DataFrame(remote.read_table(REPO, rev, first, where=ds.scalar(False))).schema
    known = [
        pl.col(name).cast(kind) if name in rows.columns else pl.lit(None, kind).alias(name)
        for name, kind in columns.items()
    ]
    return rows.select(known)


def _write_shapes(table: pl.DataFrame, file: Path) -> None:
    """The polygons of ``table`` in ``file``, as the build writes them."""
    folder, rows = file.parent / "new", table.height
    file.parent.mkdir(parents=True, exist_ok=True)
    (made,) = write_stream([table], rows, folder, rows, row_group_size=SHAPE_ROW_GROUP, geometry="geometry")
    made.replace(file)
    folder.rmdir()


def _write(table: pl.DataFrame, file: Path) -> Path:
    if "geometry" in table.columns:
        _write_shapes(table, file)
    else:
        write_table(table.to_arrow(), file)
    return file


def write(tables: Mapping[str, pl.DataFrame], rev: hub.Revision, out: Path) -> list[Path]:
    """Write to ``out`` the new file of each of ``tables`` (folder -> rows) that has rows.

    A table that the release does not have yet is left out: the next rebuild makes it, whole.
    """
    published = hub.list_files(REPO, rev)
    folders = {str(Path(name).parent) for name in published}
    gaining = sorted(folders & {folder for folder, rows in tables.items() if rows.height})
    changes = layouts(published, gaining)
    return [_write(_as_published(tables[name], name, rev), out / changes[name].added[0]) for name in gaining]
