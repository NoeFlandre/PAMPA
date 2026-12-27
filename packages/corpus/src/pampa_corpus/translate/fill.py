"""Translate what a pull request of the dataset adds without English: v4.0's new and edited rows.

The rows of ``data/`` whose ``translation`` is null are planned (``jobs.plan_all``:
``plan.rows`` skips the rows already translated), then translated by the GPU jobs. ``fill_all`` then rewrites
each data file holding such rows with their four columns, leaves the other rows and files as they are, and
commits the rewritten files to the pull request at once.
"""

import shutil
from collections.abc import Mapping
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.failures import CannotRunError
from pampa_common.files import replacing
from pampa_common.log import say

from pampa_corpus import hub
from pampa_corpus.bucket import Bucket
from pampa_corpus.build.release import REPO
from pampa_corpus.build.write import COMPRESSION
from pampa_corpus.translate import assemble, jobs, plan, route

MESSAGE = "Translate the new and edited rows (NLLB-200 3.3B)"


def filled(frame: pl.DataFrame, overrides: pl.DataFrame, translations: pl.DataFrame) -> pl.DataFrame:
    """``frame``'s four translation columns, given to its rows without a ``translation``."""
    rows = frame.with_row_index("row")
    todo = rows.filter(pl.col("translation").is_null())
    present = [name for name in route.COLUMNS if name in frame.columns]
    new = assemble.translation_columns(todo.select(present), overrides, translations)
    joined = rows.join(
        pl.concat([todo.select("row"), new], how="horizontal"), on="row", how="left", suffix="_new"
    )
    return joined.select(pl.coalesce(f"{name}_new", name).alias(name) for name in assemble.NEW_COLUMNS)


def fill_file(path: Path, overrides: pl.DataFrame, translations: pl.DataFrame) -> bool:
    """Translate the rows of the data file at ``path`` that have no translation; False when it has none."""
    old = pq.read_table(path)
    if not old.column("translation").null_count:
        return False
    columns = filled(pl.DataFrame(old), overrides, translations)
    write_columns(path, old, {name: columns[name] for name in assemble.NEW_COLUMNS})
    return True


def write_columns(path: Path, old: pa.Table, columns: Mapping[str, pl.Series]) -> None:
    """Rewrite the data file at ``path`` (read as ``old``) with ``columns`` replaced, as it was otherwise.

    Each column keeps its type, the file its metadata, row groups and compression.
    """
    table = old
    for name, column in columns.items():
        index = table.schema.get_field_index(name)
        table = table.set_column(index, table.field(name), column.to_arrow().cast(table.field(name).type))
    row_group = pq.ParquetFile(path).metadata.row_group(0).num_rows
    with replacing(path) as part:
        pq.write_table(
            table.replace_schema_metadata(old.schema.metadata),
            part,
            row_group_size=row_group,
            compression=COMPRESSION,
        )


def fill_unit(unit: str, out: Path, bucket: Bucket, scratch: Path) -> list[Path]:
    """Fill the data files of one unit in ``out`` from its results; returns the files rewritten."""
    folder = scratch / unit
    translations, overrides = jobs.unit_results(unit, bucket, folder)
    changed = [
        path for path in sorted(out.glob(plan.pattern(unit))) if fill_file(path, overrides, translations)
    ]
    shutil.rmtree(folder)
    return changed


def fill_all(pr: int, bucket: Bucket, out: Path, scratch: Path) -> int:
    """Fill every unit of pull request ``pr`` and commit the files rewritten to it; returns how many."""
    if bucket.files("work/"):
        raise CannotRunError(
            "Work shards are left: translation is not finished.", "Run translate-work until none is left."
        )
    rev = hub.pull_request_revision(REPO, pr)
    changed: list[Path] = []
    for unit in plan.units(hub.list_files(REPO, rev)):
        hub.snapshot(REPO, rev, out, [plan.pattern(unit)])
        filled_files = fill_unit(unit, out, bucket, scratch)
        say(f"{unit}: {len(filled_files)} files filled")
        changed += filled_files
    hub.add_to_pr(REPO, pr, {str(path.relative_to(out)): path for path in changed}, MESSAGE)
    return len(changed)
