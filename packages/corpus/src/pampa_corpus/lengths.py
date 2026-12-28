"""How long the text of each source is at the language-identification stage, before sentence splitting.

One row per source and unit, read from ``texts/`` (the text the Corpus fetched, one row per key):

- OSM descriptions: one ``description`` tag value (``original_text``), the string Lingua was given;
- websites: one page per URL and tag (``website``, ``contact:website``) whose fetch succeeded, given whole to
  GlotLID;
- Wikipedia and Wikivoyage: an article (``full_text`` of a fetched article) and a section (``text``), the unit
  SaT split; no detector, their language is the edition's.

A blank text is no text. Characters are Unicode code points; words are runs of non-space characters, as the
card counts them (``stats.WORD``). Each unit gets its count, the median, mean, 10th, 90th and 99th
percentiles of both, and the share of texts of at most SHORT_CHARS characters and SHORT_WORDS words.

    pampa-corpus text-lengths --revision main --out lengths.json
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
from pampa_common.files import save_text
from pampa_common.log import counted

from pampa_corpus import hub
from pampa_corpus.build.release import REPO
from pampa_corpus.publish.stats import WORD

SHORT_CHARS = 50
SHORT_WORDS = 10
PERCENTILES = (10, 90, 99)
FOLDER = "texts"


@dataclass(frozen=True)
class Unit:
    """A unit of text: its source, its name, its ``texts/`` table and key, its text column and filter."""

    source: str
    name: str
    table: str
    key: tuple[str, ...]
    column: str
    usable: pl.Expr | None = None  # the rows whose text counts, besides being non-blank; None: all


UNITS = (
    Unit("OSM descriptions", "tag value", "osm/descriptions", ("description_identity",), "original_text"),
    Unit("Websites", "page", "website/pages", ("url", "field"), "text", pl.col("text_status") == "success"),
    *(
        unit
        for project in ("Wikipedia", "Wikivoyage")
        for unit in (
            Unit(
                project,
                "article",
                f"{project.lower()}/documents",
                ("document_id",),
                "full_text",
                pl.col("fetch_status") == "ok",
            ),
            Unit(project, "section", f"{project.lower()}/sections", ("section_id",), "text"),
        )
    ),
)


def measure(texts: pl.LazyFrame, column: str) -> pl.DataFrame:
    """`chars` and `words` of each text of `column`."""
    text = pl.col(column)
    return texts.select(
        chars=text.str.len_chars().cast(pl.Int64), words=text.str.count_matches(WORD).cast(pl.Int64)
    ).collect(engine="streaming")


def summary(sizes: pl.DataFrame) -> dict[str, Any]:
    """The count; median, mean and PERCENTILES of `chars` and `words`; the share of short texts."""
    stats: dict[str, Any] = {"n": sizes.height}
    for column in ("chars", "words"):
        values = pl.col(column)
        stats |= sizes.select(
            **{f"{column}_median": values.median(), f"{column}_mean": values.mean()},
            **{f"{column}_p{p}": values.quantile(p / 100, interpolation="linear") for p in PERCENTILES},
        ).row(0, named=True)
    return stats | sizes.select(
        share_chars_le_50=(pl.col("chars") <= SHORT_CHARS).mean(),
        share_words_le_10=(pl.col("words") <= SHORT_WORDS).mean(),
    ).row(0, named=True)


def _texts(folder: Path, unit: Unit) -> pl.LazyFrame:
    """The usable, non-blank texts of a unit, one per key (the first, in file order)."""
    text = pl.col(unit.column)
    return (
        pl.scan_parquet(folder / unit.table / "*.parquet")
        .filter(text.str.strip_chars().str.len_chars() > 0)
        .filter(True if unit.usable is None else unit.usable)
        .unique(list(unit.key), keep="first", maintain_order=True)
        .select(unit.column)
    )


def table(folder: Path) -> list[dict[str, Any]]:
    """`summary` of every unit whose table is under `folder` (a local copy of ``texts/``)."""
    units = [unit for unit in UNITS if (folder / unit.table).is_dir()]
    return [
        {"source": unit.source, "unit": unit.name, **summary(measure(_texts(folder, unit), unit.column))}
        for unit in counted(units, "units of text measured")
    ]


def write(folder: Path, out: Path, revision: str) -> Path:
    """Write `table` of `folder`, read from the Corpus at `revision`, to `out` as JSON."""
    out.parent.mkdir(parents=True, exist_ok=True)
    save_text(out, json.dumps({"revision": revision, "units": table(folder)}, indent=2) + "\n")
    return out


def main(revision: str, out: Path, work: Path) -> Path:
    """Download the ``texts/`` tables of UNITS at `revision` once, then write their lengths to `out`."""
    patterns = [f"{FOLDER}/{unit.table}/*" for unit in UNITS]
    local = hub.snapshot(REPO, hub.Revision(revision), work, patterns)
    return write(local / FOLDER, out, revision)
