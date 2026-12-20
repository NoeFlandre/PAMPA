"""Tests of the report's figure builds that need no Hub access.

Run:  uv run --project ../../packages/corpus --with pytest pytest test_preprint.py
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import corpus
import matplotlib as mpl
import polars as pl
from style import DEJAVU, INTER, style

if TYPE_CHECKING:
    from pathlib import Path

TYPE_3 = 3  # the PDF font type of Inter
WIDE = 3.0  # a line width no default uses


def test_the_land_use_rows_are_those_lfm_said_yes_to(tmp_path: Path) -> None:
    """Only the rows whose LFM2.5 decision is yes, not those it said no to or failed on."""
    labels = tmp_path / "labels" / "lfm25"
    labels.mkdir(parents=True)
    pl.DataFrame({"id": ["a", "b", "c"], "decision": ["yes", "no", "failed"]}).write_parquet(
        labels / "decisions.parquet"
    )
    data = pl.LazyFrame({"id": ["a", "b", "c", "d"], "lat": [1.0, 2.0, 3.0, 4.0]})

    assert corpus.landuse(tmp_path, data).collect()["id"].to_list() == ["a"]


def test_a_style_starts_from_matplotlib_defaults_whatever_the_local_matplotlibrc() -> None:
    """A setting made before is gone inside a style, and back after it."""
    mpl.rcParams["axes.linewidth"] = WIDE
    with style(DEJAVU):
        assert mpl.rcParams["axes.linewidth"] == mpl.rcParamsDefault["axes.linewidth"]
        assert mpl.rcParams["font.family"] == ["DejaVu Sans"]
    with style(INTER):
        assert mpl.rcParams["pdf.fonttype"] == TYPE_3
    assert mpl.rcParams["axes.linewidth"] == WIDE
