"""Check that no page of the documentation is too long.

A page grows by a few lines in each pull request until nobody reads it. So a page of more than ``LIMIT`` words
fails, unless it says why it has to be long::

    <!-- long page: the plan of one day, read from top to bottom -->

Code blocks and comments do not count. Neither do the pages written from the code, the card templates and the
copies the tests compare with.

Usage, at the root of the repository: ``git ls-files | python -m pampa_common.doc_length``.
Standard library only.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

from pampa_common.doc_names import is_page

LIMIT = 1500

_NOT_TEXT = re.compile(r"^ *```.*?^ *```|<!--.*?-->", re.MULTILINE | re.DOTALL)
_WORD = re.compile(r"\S*\w\S*")
_REASON = re.compile(r"^<!-- long page: *\w", re.MULTILINE)
_FROM_THE_CODE = "docs/tables.md"


def problem(name: str, page: str) -> str:
    """What is wrong with the length of ``page``, or nothing."""
    words = len(_WORD.findall(_NOT_TEXT.sub("", page)))
    explained = bool(_REASON.search(page))
    if words > LIMIT and not explained:
        return (
            f"{name}: {words} words, over {LIMIT}. Remove what is said elsewhere or finished, or split it. "
            "If neither helps, say why in the page: <!-- long page: the reason -->"
        )
    if words <= LIMIT and explained:
        return f"{name}: {words} words, so it needs no reason to be long. Remove it"
    return ""


def _is_written_by_hand(path: Path) -> bool:
    return is_page(path) and not path.as_posix().endswith(_FROM_THE_CODE)


def main() -> int:
    """Check every page of the files listed on standard input; the exit status."""
    pages = list(filter(_is_written_by_hand, map(Path, sys.stdin.read().splitlines())))
    problems = list(filter(None, (problem(str(path), path.read_text(encoding="utf-8")) for path in pages)))
    print("\n".join(problems) or f"{len(pages)} pages: none is over {LIMIT} words")  # noqa: T201
    return int(bool(problems))


if __name__ == "__main__":
    raise SystemExit(main())
