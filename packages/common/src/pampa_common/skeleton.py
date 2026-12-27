"""Lock a dataset card's structure, and check that every table and figure carries a legend.

The skeleton is a card's headings and table columns, in order.

A card's prose lives in its template and its numbers come from the data; what readers navigate by is
its structure. The skeleton keeps that structure and nothing else: each heading with its level, and
the header row of each table, with every number written ``N``. Front matter and code blocks are left
out. A package commits its card's skeleton as a snapshot, and its publisher and CI refuse a card
whose skeleton differs: a structural change then needs a deliberate update of the snapshot.

A legend is the paragraph just before a table or figure, which introduces it, and the italic
``*Table: …*`` or ``*Figure: …*`` caption just after it, which says what it shows and in which
units. Figures on adjacent lines share one legend.

Usage, standard library only::

    python -m pampa_common.skeleton write README.md dataset/card.skeleton
    python -m pampa_common.skeleton check README.md dataset/card.skeleton  # exits 1 on a change
    python -m pampa_common.skeleton legends README.md  # exits 1 if a table or figure lacks a legend
"""

import difflib
import re
import sys
from itertools import pairwise
from pathlib import Path

from pampa_common.files import save_text

_FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.DOTALL)
_CODE = re.compile(r"^```.*?^```[^\n]*$", re.MULTILINE | re.DOTALL)
_HEADING = re.compile(r"^#{1,6} \S")
_RULE = re.compile(r"^\|[\s:|-]+\|$")  # a table's |---|:--:| line
_NUMBER = re.compile(r"\d[\d,.]*")
_BLOCKS = re.compile(r"\n[ \t]*\n")
_CAPTION = ("*Figure:", "*Table:")
_NOT_INTRO = ("#", "<", "|", "![", *_CAPTION)


def _text(card: str) -> str:
    """``card`` without its front matter and code blocks."""
    return _CODE.sub("", _FRONT_MATTER.sub("", card))


def _cells(row: str) -> str:
    """A table row with its cells trimmed: ``| a | b |``."""
    return "| " + " | ".join(cell.strip() for cell in row.strip().strip("|").split("|")) + " |"


def _structural(line: str, following: str) -> bool:
    """Whether ``line`` is a heading, or a table's header row (the line above its ``|---|`` rule)."""
    return bool(_HEADING.match(line)) or (line.startswith("|") and bool(_RULE.match(following.strip())))


def skeleton(card: str) -> str:
    """The headings and table header rows of ``card``, one per line, numbers written ``N``."""
    lines = _text(card).splitlines()
    kept = [
        _cells(line) if line.startswith("|") else line.strip()
        for line, following in pairwise([*lines, ""])
        if _structural(line, following)
    ]
    return "".join(f"{_NUMBER.sub('N', line)}\n" for line in kept)


def changes(card: str, snapshot: str) -> list[str]:
    """The diff from ``snapshot`` to the skeleton of ``card``; empty when the structure is unchanged."""
    diff = difflib.unified_diff(
        snapshot.splitlines(), skeleton(card).splitlines(), "snapshot", "card", lineterm=""
    )
    return list(diff)


def _lacks_legend(before: str, block: str, after: str) -> bool:
    """Whether ``block`` is a table or figure without an intro ``before`` it or a caption ``after`` it.

    A figure right under the card's title is its opening picture: its caption is enough.
    """
    exhibit = block.startswith(("|", "!["))
    opening = block.startswith("![") and before.startswith("# ")
    return exhibit and ((before.startswith(_NOT_INTRO) and not opening) or not after.startswith(_CAPTION))


def missing_legends(card: str) -> list[str]:
    """The first line of each table or figure of ``card`` that lacks an intro before or a caption after."""
    blocks = [block.strip() for block in _BLOCKS.split(_text(card)) if block.strip()]
    edges = ["#", *blocks, ""]  # nothing before the first block introduces it
    return [
        block.splitlines()[0]
        for before, block, after in zip(edges[:-2], blocks, edges[2:], strict=True)
        if _lacks_legend(before, block, after)
    ]


class CardStructureError(ValueError):
    """A card that leaves its frozen skeleton, or with a table or figure without a legend."""


def require(card: str, snapshot: str) -> None:
    """Refuse ``card`` when its structure is not ``snapshot``'s, or a table or figure has no legend.

    Raises:
        CardStructureError: with the headings and table rows added (+) or dropped (-), and the first line
            of each table or figure without an intro before it and a caption after it.
    """
    if found := changes(card, snapshot) + [f"no legend: {line}" for line in missing_legends(card)]:
        raise CardStructureError("\n".join(found))


def _report(found: list[str], fine: str) -> int:
    """Print ``found``, or ``fine`` when it is empty; return the exit status."""
    for line in found or [fine]:
        print(line)  # noqa: T201
    return 1 if found else 0


def main(argv: list[str]) -> int:
    """Entry point: ``write``, ``check`` or ``legends``, then the card (and the snapshot for the first two).

    ``write CARD SNAPSHOT`` saves the card's skeleton, ``check CARD SNAPSHOT`` compares it with the
    snapshot, and ``legends CARD`` lists the tables and figures without a legend.
    """
    command, card_path, *snapshot_path = argv
    card = Path(card_path).read_text(encoding="utf-8")
    if command == "legends":
        return _report(missing_legends(card), f"every table and figure of {card_path} has a legend")
    snapshot = Path(*snapshot_path)
    if command == "write":
        save_text(snapshot, skeleton(card))
        return 0
    found = changes(card, snapshot.read_text(encoding="utf-8"))
    return _report(found, f"{card_path} keeps the structure of {snapshot}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
