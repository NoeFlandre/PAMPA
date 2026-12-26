"""What the three dataset cards share. Standard library only."""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

IMAGE_ENV = "PAMPA_IMAGE"  # set in a container image's jobs: the image they run from
_CHANGELOG_ROW = re.compile(r"^\| (v\d+(?:\.\d+)*) \| \d{4}-\d{2}-\d{2} \|", re.MULTILINE)


def code_reference(code: str) -> str:
    """``code`` (the card's link to the package's code), with the container image the job ran from, if any."""
    image = os.environ.get(IMAGE_ENV)
    return f"{code}, run from the container image `{image}`" if image else code


def table(header: Sequence[str], rows: Iterable[Sequence[str]], *, left: int = 1) -> str:
    """A Markdown table. The first ``left`` columns hold text and align left, the others align right."""
    rule = "---|" * left + "---:|" * (len(header) - left)
    return "\n".join([_row(header), f"|{rule}", *map(_row, rows)])


def _row(cells: Sequence[str]) -> str:
    return f"| {' | '.join(cells)} |"


def newest_version(card: str) -> str:
    """The release ``card`` describes: the version of its changelog's first row, e.g. ``v4.0.2``."""
    return str(_CHANGELOG_ROW.findall(card)[0])
