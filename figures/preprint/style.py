"""The two Matplotlib styles of the report's charts and maps, independent of any local matplotlibrc.

The card figures of the Corpus and the Photos histogram use DejaVu Sans (Matplotlib's own font), embedded as
TrueType. The Assessment charts and the Photos map use Inter, which is a CFF font: embedded as TrueType (42) a
PDF viewer substitutes another font, so it goes in as Type 3.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import matplotlib as mpl

if TYPE_CHECKING:
    from collections.abc import Generator

    from matplotlib.typing import RcKeyType

DEJAVU: dict[RcKeyType, Any] = {"font.family": "DejaVu Sans", "pdf.fonttype": 42}
INTER: dict[RcKeyType, Any] = {
    # Inter first, then DejaVu Sans for any glyph Inter lacks (Matplotlib falls back only across font.family).
    "font.family": ["Inter", "sans-serif", "DejaVu Sans"],
    "text.hinting": "no_hinting",  # the default hinting narrows Inter's letters
    "figure.dpi": 200,
    "pdf.fonttype": 3,
}


@contextmanager
def style(rc: dict[RcKeyType, Any]) -> Generator[None]:
    """Matplotlib's defaults with ``rc`` on top, for the figures drawn inside."""
    with mpl.rc_context():
        mpl.rcdefaults()
        with mpl.rc_context(rc):
            yield
