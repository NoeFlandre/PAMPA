"""Data contracts: what every Parquet file must hold before a commit sends it to the Hub.

Each file is checked by the columns it has, so the same contract covers the photo shards, the index, the
scores, the captions and their embeddings: one row per photo (``platform`` and ``photo_id``, or ``photo_id``
alone in a table of one platform), or per photo and ``polygon_id`` in a table that has it, each always
present, a license for every photo, coordinates on the globe for every stored photo, and landscape scores
between 0 and 1. A file shared on the Hub holds no image of a photo whose license does not allow sharing it
(``attribution.is_open``): those live in the private repo. A column without a rule is free.

``hub.commit`` runs ``enforce`` on the files it adds, so a job that wrote a broken table fails loudly
instead of publishing it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl
import pyarrow.parquet as pq
from pampa_common.contracts import Rule, applied, broken, not_null, one_row_per, refuse, within

from pampa_photos import attribution

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    import pyarrow as pa

NOT_NULL = ("platform", "photo_id", "polygon_id", "license")
ON_THE_GLOBE = {"lat": 90, "lon": 180}  # the bound of each coordinate, either side of zero
# The index keeps every attempt with the coordinates its source gave: only stored photos must be on the globe.
STORED = pl.col("status") == "ok"


def _on_the_globe(bound: int, columns: list[str]) -> Callable[[pl.Expr], pl.Expr]:
    stored = STORED if "status" in columns else pl.lit(value=True)
    return lambda c: (stored & ~(c.abs() <= bound).fill_null(value=False)).sum()


def _rules(columns: list[str]) -> dict[str, pl.Expr]:
    """The rules that apply to a table of ``columns``, each with its count (``applied``)."""
    rules: list[Rule] = [
        *not_null(*NOT_NULL),
        *((name, f"outside [-{b}, {b}]", _on_the_globe(b, columns)) for name, b in ON_THE_GLOBE.items()),
        *within(0, 1, "score_landscape"),
    ]
    key = [name for name in ("platform", "photo_id", "polygon_id") if name in columns]
    return applied(rules, columns) | (one_row_per(*key) if "photo_id" in key else {})


def closed_images(table: pa.Table) -> pl.Series:
    """For each row of a table with `license` and `image`: whether it holds an image it may not share."""
    frame = pl.DataFrame(table.select(["license", "image"]))
    closed = [raw for raw in frame["license"].unique().sort().to_list() if not attribution.is_open(raw)]
    has_image = pl.col("image").struct.field("bytes").is_not_null()
    return frame.select((has_image & pl.col("license").is_in(closed)).fill_null(value=True).alias("closed"))[
        "closed"
    ]


def _closed_problems(file: Path, columns: list[str]) -> list[str]:
    """The images of a shared table whose license does not allow sharing them, if it holds images."""
    if not {"image", "license"} <= set(columns):
        return []
    found = int(closed_images(pq.read_table(file, columns=["license", "image"])).sum())
    return [f"image: {found} of a license that does not allow sharing"] if found else []


def problems(file: Path, *, shared: bool = True) -> list[str]:
    """What is wrong with the Parquet ``file``; empty when it keeps its contract.

    A ``shared`` file (anything but the private repo) must also hold no image it may not share.
    """
    columns = list(pl.read_parquet_schema(file))
    closed = _closed_problems(file, columns) if shared else []
    return broken(file, _rules(columns)) + closed


def enforce(files: Iterable[Path], *, shared: bool = True) -> None:
    """Raise ``ContractError`` with every problem of the Parquet ``files`` (others are skipped), if any."""
    refuse(
        f"{file}: {problem}"
        for file in files
        if file.suffix == ".parquet"
        for problem in problems(file, shared=shared)
    )
