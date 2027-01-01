"""Read some rows and columns of a Parquet file on the Hugging Face Hub, without the rest of the file.

Needs the ``hub`` and ``parquet`` extras.
"""

import polars as pl
import pyarrow as pa
import pyarrow.dataset as ds

from pampa_common import retry
from pampa_common.hub import Hub, Revision
from pampa_common.log import counted

# Columns that lie close together in a row group are read in one request, with what is between them: the Hub
# limits the requests, not the bytes.
_IN_ONE_REQUEST = ds.ParquetFileFormat(  # ty: ignore[possibly-missing-attribute]
    default_fragment_scan_options=ds.ParquetFragmentScanOptions(  # ty: ignore[possibly-missing-attribute]
        pre_buffer=True, cache_options=pa.CacheOptions(hole_size_limit=2**20, range_size_limit=2**25)
    )
)


def read_table(
    repo: str,
    rev: Revision,
    path: str,
    *,
    columns: list[str] | None = None,
    where: ds.Expression | None = None,
) -> pa.Table:
    """The rows ``where`` of one Parquet file of the dataset ``repo`` at ``rev``, with these ``columns``.

    Only what they need is downloaded. The columns of ``where`` are read first, then the rest of the row
    groups that hold such a row.
    """

    def read() -> pa.Table:
        with Hub().open(f"datasets/{repo}@{rev}/{path}") as file:
            table = _IN_ONE_REQUEST.make_fragment(file)
            if where is None:
                return table.to_table(columns=columns)
            groups = [group for group in table.split_by_row_group(where) if group.count_rows(filter=where)]
            empty = table.physical_schema.empty_table()
            return pa.concat_tables(
                [empty.select(columns or empty.column_names)]
                + [group.to_table(columns=columns, filter=where) for group in groups]
            )

    return retry.retry(read)


def read_folder(
    repo: str, rev: Revision, folder: str, *, columns: list[str], where: ds.Expression
) -> pl.DataFrame:
    """The rows ``where`` of every Parquet file of ``folder`` of the dataset ``repo`` at ``rev``."""
    files = [path for path in Hub().list_repo_files(repo, revision=rev) if path.startswith(f"{folder}/")]
    tables = (
        pl.DataFrame(read_table(repo, rev, path, columns=columns, where=where))
        for path in counted(sorted(files), f"files of {folder} read")
    )
    return pl.concat(tables)
