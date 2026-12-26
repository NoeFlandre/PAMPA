"""The files of a run root or a published folder that several commands read or write."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import polars as pl
from pampa_common.files import replacing

from pampa_assessment.record import RunRecord

SHAPES_FILE = "shapes.parquet"


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` in one step, so a reader never sees half of it."""
    with replacing(path) as temporary:
        temporary.write_text(text, encoding="utf-8")


def run_pool(root: Path, columns: list[str] | None = None) -> pl.DataFrame:
    """Return the run's pool, the texts its sample was drawn from: its ``pool.parquet``, else its sample.

    The WorldCover sentence runs label only their sample, so it is their pool.
    """
    path = root / "pool.parquet"
    return pl.read_parquet(path if path.exists() else root / "order.parquet", columns=columns)


def read_shapes(root: Path) -> list[Any]:
    """Return the polygons of the sample, when ``sample-shapes`` has kept them."""
    path = root / SHAPES_FILE
    if not path.exists():
        return []
    import shapely

    return list(shapely.from_wkb(pl.read_parquet(path)["geometry"].to_list()))


def published_record(folder: Path) -> RunRecord:
    """Return the record of a published folder, from its ``summary.json``."""
    written = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    return RunRecord(
        landuse=written["landuse"],
        task=written.get("task", "eunis"),
        unit=written.get("unit", "sentence"),
    )
