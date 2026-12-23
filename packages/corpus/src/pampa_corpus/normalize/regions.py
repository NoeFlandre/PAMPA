"""Where a row is: its Geofabrik extract, and the country and continent of its coordinates."""

import polars as pl
from pampa_common import countries

# Geofabrik file stems are ``<region>-latest``.
SUFFIX = "-latest"
PLACED = ("country", "continent")


def located(frame: pl.DataFrame) -> pl.DataFrame:
    """``frame`` with the ``country`` and ``continent`` of its ``lat`` and ``lon``, right after ``region``.

    They come from the borders (``pampa_common.countries``), as in PAMPA Photos, not from the extract. A
    country has one continent there: all of Russia is in Europe. Values ``frame`` already had are replaced.
    """
    others = [c for c in frame.columns if c not in PLACED]
    after = others.index("region") + 1
    return countries.place(frame).select(*others[:after], *PLACED, *others[after:])
