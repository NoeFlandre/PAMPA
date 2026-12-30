"""Write frames as ``train-XXXXX-of-YYYYY.parquet`` shards, atomically per directory."""

import json
import math
import shutil
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import shapely
from pampa_common import parquet
from pampa_common.files import replacing
from pampa_common.layout import shard_file

ROW_GROUP_SIZE = 100_000
# Vectors take about 1.6 kB a row once compressed: 20,000 rows make groups of about 32 MB, well within the
# 300 MB the Hub viewer reads at once.
VECTOR_ROW_GROUP = 20_000
# Shapes take about 0.9 kB a row once compressed, unevenly: groups of 100,000 rows reached 244 MB.
# 10,000 rows keep each group far below the viewer's 300 MB, even where large relations cluster.
SHAPE_ROW_GROUP = 10_000
COMPRESSION = "zstd"


def geo_metadata(column: str) -> dict[bytes, bytes]:
    """The GeoParquet 1.1 footer of a WKB ``column`` of MultiPolygons in lon/lat (no ``crs``: OGC:CRS84)."""
    geo = {
        "version": "1.1.0",
        "primary_column": column,
        "columns": {column: {"encoding": "WKB", "geometry_types": ["MultiPolygon"]}},
    }
    return {b"geo": json.dumps(geo).encode()}


def multipolygons(wkb: pl.Series) -> pl.Series:
    """``wkb`` with each Polygon as a one-part MultiPolygon; a MultiPolygon or a null keeps its bytes.

    Raises ``ValueError`` on any other geometry, which a column declared MultiPolygon cannot hold.
    """
    geometries = shapely.from_wkb(wkb.to_numpy())
    kinds = shapely.get_type_id(geometries)
    polygons = kinds == shapely.GeometryType.POLYGON
    others = (
        ~polygons & (kinds != shapely.GeometryType.MULTIPOLYGON) & (kinds != shapely.GeometryType.MISSING)
    )
    if others.any():
        raise ValueError(f"{wkb.name}: {int(others.sum())} shape(s) neither Polygon nor MultiPolygon")
    if not polygons.any():
        return wkb
    wrapped = shapely.to_wkb(shapely.multipolygons(geometries[polygons][:, np.newaxis]))
    return wkb.clone().scatter(np.flatnonzero(polygons), pl.Series(wrapped, dtype=pl.Binary))


def _described(
    frames: Iterable[pl.DataFrame], geometry: str | None
) -> tuple[Iterable[pl.DataFrame], dict[bytes, bytes]]:
    """``frames`` with ``geometry`` as MultiPolygons, and its GeoParquet footer (none without a geometry)."""
    if not geometry:
        return frames, {}
    return (frame.with_columns(multipolygons(frame[geometry])) for frame in frames), geo_metadata(geometry)


def _table(df: pl.DataFrame, footer: Mapping[bytes, bytes]) -> pa.Table:
    table = df.to_arrow()
    return table.replace_schema_metadata(footer) if footer else table


def _full_groups(frames: Iterable[pl.DataFrame], size: int) -> Iterator[pl.DataFrame]:
    """The rows of ``frames`` in frames of a multiple of ``size`` rows, but the last.

    So a shard has the same row groups however its rows come: one frame or many small ones.
    """
    rest: list[pl.DataFrame] = []
    for frame in frames:
        if frame.is_empty():
            continue
        rows = pl.concat([*rest, frame], rechunk=True)
        whole = rows.height - rows.height % size
        yield rows.head(whole)
        rest = [rows.slice(whole)]
    yield from rest


class _Shards:
    """Fills ``count`` shards of ``size`` rows in order, opening each file on demand."""

    def __init__(
        self, folder: Path, count: int, size: int, row_group_size: int, footer: Mapping[bytes, bytes]
    ) -> None:
        self.folder, self.count, self.size = folder, count, size
        self.row_group_size, self.footer = row_group_size, footer
        self.index, self.filled, self.writer = 0, 0, None
        self.rows = 0

    def _open(self, table: pa.Table) -> pq.ParquetWriter:
        # `write_stream` renames the whole folder once every shard is written.
        # ast-grep-ignore: one-way-to-write-parquet
        return pq.ParquetWriter(
            self.folder / shard_file(self.index, self.count),
            parquet.stamped(table.schema),
            compression=COMPRESSION,
            write_page_index=True,
        )

    def write(self, df: pl.DataFrame) -> None:
        self.rows += df.height
        while df.height and self.index < self.count:
            part = df.head(self.size - self.filled)
            table = _table(part, self.footer)
            self.writer = self.writer or self._open(table)
            self.writer.write_table(table, row_group_size=self.row_group_size)
            self.filled += part.height
            df = df.slice(part.height)
            if self.filled == self.size:
                self.close()

    def close(self) -> None:
        if self.writer:
            self.writer.close()
            self.index, self.filled, self.writer = self.index + 1, 0, None


def write_table(table: pa.Table, path: Path, *, row_group_size: int = ROW_GROUP_SIZE) -> Path:
    """Write ``table`` and its footer to ``path`` in groups of at most ``row_group_size`` rows, page-indexed.

    The page index lets the Hub viewer read one page of a group instead of the whole group.
    """
    return parquet.save(
        path, table, row_group_size=row_group_size, compression=COMPRESSION, write_page_index=True
    )


def with_last_columns(path: Path, columns: pl.DataFrame) -> None:
    """Rewrite the file at ``path`` with ``columns``, all strings, as its last ones, and as it was otherwise.

    ``columns`` has one row per row of the file, in its order. A column of the same name is replaced.
    """
    table = pq.read_table(path)
    table = table.select([name for name in table.column_names if name not in columns.columns])
    for column in columns:
        table = table.append_column(column.name, column.to_arrow().cast(pa.string()))
    write_table(table, path, row_group_size=pq.read_metadata(path).row_group(0).num_rows)


def write_stream(
    frames: Iterable[pl.DataFrame],
    total: int,
    out: Path,
    rows_per_shard: int,
    *,
    row_group_size: int = ROW_GROUP_SIZE,
    geometry: str | None = None,
    metadata: Mapping[bytes, bytes] | None = None,
) -> list[Path]:
    """Replace ``out`` with ``total`` rows streamed from ``frames``; returns the shard paths.

    ``geometry`` names a WKB column of polygons, written as MultiPolygons (``multipolygons``) and described as
    GeoParquet; ``metadata`` goes in every shard's footer (``pampa_common.layout.provenance``). ``out``
    is left as it was when ``frames`` do not hold ``total`` rows, and removed when ``total`` is 0.
    """
    if total == 0:
        shutil.rmtree(out, ignore_errors=True)
        return []
    frames, geo = _described(frames, geometry)
    footer = {**geo, **(metadata or {})}
    count = math.ceil(total / rows_per_shard)
    with replacing(out) as folder:
        folder.mkdir(parents=True)
        shards = _Shards(folder, count, rows_per_shard, row_group_size, footer)
        for frame in _full_groups(frames, row_group_size):
            shards.write(frame)
        shards.close()
        if shards.rows != total:
            raise ValueError(f"{out}: expected {total} rows, got {shards.rows}")
    return sorted(out.iterdir())
