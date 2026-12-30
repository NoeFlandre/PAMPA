"""Rebuild published rows from their raw inputs, and compare them with the release.

``check`` runs the real rebuild (``rebuild.build``) on Geofabrik extracts and on ``texts/``, then compares
the polygons and the sentences it writes with those of a release. It uploads nothing. It takes one region,
with the neighbours whose extracts overlap it, or the whole Corpus. For one region it reads only that
region's rows and the few columns of ``texts/`` that the rebuild uses, so it needs a few minutes and no large
disk.

What is made again: which polygons are kept, the extract that gives each its region, their outline, centre,
area, name, tag, country and continent, and the polygons of each text. What is not: the sentences, their
labels, translations and vectors come from models, so the rebuild takes the published sentences as they are.
Their labels and vectors stay valid because no id and no text changes, which the comparison checks.

Two differences are not faults:

- A text that no polygon of the extracts names keeps its published polygons (``carried``, issue 307). These
  rows compare equal without being rebuilt, so more of them than expected is a failure.
- The last digits of a centre or an area depend on the computer (``CLOSE``).
"""

import json
import shutil
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import polars as pl
import polars.selectors as cs
import pyarrow.dataset as ds
from pampa_common import parquet
from pampa_common.crosscheck import Check, differences, run
from pampa_common.log import counted

from pampa_corpus import facts, hub, rebuild
from pampa_corpus.build.release import REPO

CLOSE = 1e-7  # relative above 1, else absolute: about 1 cm to 2 m on the ground
DIGITS = 9  # significant digits compared first, finer than CLOSE
DATA, SHAPES, REPORT = "data/*/*/*.parquet", "polygons/shapes/*.parquet", "provenance/v5/rebuild.json"
DOCUMENTS = ["document_id", "language", "project", "revision_id"]  # what the rebuild reads of an article
READERS = 8  # files read at once


# --- the published side -------------------------------------------------------------------------------------


def _save(
    rev: hub.Revision, dest: Path, columns: list[str] | None, where: ds.Expression | None, path: str
) -> None:
    """Write the rows ``where`` of one table of the release to ``path`` in ``dest``, if there are any."""
    table = hub.read_table(REPO, rev, path, columns=columns, where=where)
    if where is None or table.num_rows:
        parquet.save(dest / path, table)


def _tables(files: Iterable[str], *folders: str) -> list[str]:
    """The Parquet files among ``files`` that are in ``folders``."""
    return [path for path in files if path.startswith(folders) and path.endswith(".parquet")]


def fetch(rev: hub.Revision, dest: Path, regions: Sequence[str]) -> None:
    """Put in ``dest`` what the check reads of the release: the rows of ``regions`` (none: all) and texts."""
    if not regions:
        hub.snapshot(REPO, rev, dest, [*rebuild.TEXTS, "data/*", "polygons/shapes/*"])
        return
    hub.snapshot(REPO, rev, dest, ["texts/osm/*"])
    files = sorted(hub.list_files(REPO, rev))
    here = ds.field("region").isin(regions)
    with ThreadPoolExecutor(READERS) as pool:
        tables = _tables(files, "data/", "polygons/shapes/")
        rows = pool.map(partial(_save, rev, dest, None, here), tables)
        list(counted(rows, "tables read", total=len(tables)))
        articles = _tables(files, *(f"texts/{name}/documents/" for name in rebuild.ARTICLES))
        texts = pool.map(partial(_save, rev, dest, DOCUMENTS, None), articles)
        list(counted(texts, "tables of articles read", total=len(articles)))
        list(pool.map(partial(_save, rev, dest, facts.READ, None), _tables(files, f"{facts.FACTS}/")))


# --- the comparison -----------------------------------------------------------------------------------------


def _differs(name: str, dtype: pl.DataType) -> pl.Expr:
    """Whether a row of ``differences`` has two values of ``name`` (numbers: more than ``CLOSE`` apart)."""
    here, there = pl.col(name), pl.col(f"{name}_there")
    if not dtype.is_float():
        return here.ne_missing(there)
    apart = (here - there).abs() > CLOSE * pl.max_horizontal(1.0, there.abs())
    return apart.fill_null(here.is_null() != there.is_null())


def changed(rebuilt: pl.LazyFrame, published: pl.LazyFrame, on: str) -> pl.DataFrame:
    """The keys ``on`` that only one table has, or whose rows differ, with the ``columns`` that differ."""
    rounded = cs.float().round_sig_figs(DIGITS)
    rows = differences(rebuilt.with_columns(rounded), published.with_columns(rounded), on=on)
    shared = {name: dtype for name, dtype in rows.schema.items() if f"{name}_there" in rows.columns}
    names = [pl.when(_differs(name, dtype)).then(pl.lit(name)) for name, dtype in shared.items()]
    found = pl.col("found").replace({"here": "only rebuilt", "there": "only published", "both": "different"})
    return (
        rows.select(on, found=found, columns=pl.concat_list(names).list.drop_nulls())
        .filter((pl.col("found") != "different") | (pl.col("columns").list.len() > 0))
        .with_columns(columns=pl.when(pl.col("found") == "different").then("columns"))
        .sort(on)
    )


def _in_regions(table: pl.LazyFrame, regions: Sequence[str]) -> pl.LazyFrame:
    """The rows of ``regions`` (none: all): the rebuild also writes the neighbours' polygons."""
    return table.filter(pl.col("region").is_in(regions)) if regions else table


def polygons_changed(root: Path, regions: Sequence[str]) -> pl.DataFrame:
    """The polygons of ``regions`` that the rebuild did not write as they are published."""
    outline = pl.col("geometry").hash()
    rebuilt, published = (
        _in_regions(pl.scan_parquet(root / side / SHAPES), regions).with_columns(outline)
        for side in ("out", "release")
    )
    return changed(rebuilt, published, "polygon_id")


def sentences_changed(root: Path) -> pl.DataFrame:
    """The sentences that the rebuild did not write as they are published."""
    return changed(*(pl.scan_parquet(root / side / DATA) for side in ("out", "release")), "id")


def texts_lost(root: Path, carried: int) -> pl.DataFrame:
    """The problems the rebuild reports, and its ``carried`` texts when there are more than expected."""
    report = json.loads((root / "out" / REPORT).read_text(encoding="utf-8"))
    found = report["carried"]["documents"]
    more = [f"{found} texts kept their published polygons, {carried} expected"] if found > carried else []
    return pl.DataFrame({"problem": [*report["problems"], *more]}, schema={"problem": pl.String})


def checks(regions: Sequence[str], carried: int) -> tuple[Check, ...]:
    """What must hold in a folder with the rebuilt tables in ``out`` and the published ones in ``release``."""
    both = lambda *patterns: tuple(f"{side}/{p}" for side in ("out", "release") for p in patterns)  # noqa: E731
    return (
        Check(
            "every text of the sentences finds its polygons in the raw extracts",
            (f"out/{REPORT}",),
            partial(texts_lost, carried=carried),
        ),
        Check(
            "the rebuilt polygons are the published ones",
            both(SHAPES),
            partial(polygons_changed, regions=regions),
        ),
        Check("the rebuilt sentences are the published ones", both(DATA), sentences_changed),
    )


def check(
    revision: str,
    work: Path,
    workers: int,
    *,
    regions: Sequence[str],
    neighbours: Sequence[str],
    carried: int,
) -> int:
    """Rebuild ``regions`` (none: all) in ``work`` and compare them with ``revision``: how many checks failed.

    ``neighbours`` are the regions whose extracts overlap them. An extract already read into ``work`` is not
    read again.
    """
    for side in ("out", "release"):  # another release or region may have left its files there
        shutil.rmtree(work / side, ignore_errors=True)
    rebuild.stage_all(work, workers, [*regions, *neighbours])
    release = work / "release"
    fetch(hub.revision_of(REPO, revision), release, regions)
    rebuild.build(0, work, release, release)
    return run(work, checks(regions, carried))
