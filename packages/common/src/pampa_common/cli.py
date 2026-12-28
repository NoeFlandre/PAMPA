"""What the packages' command lines share. Standard library only.

Typer turns a ``ValueError`` raised by an option's ``parser`` into a usage error (exit 2) that names the
option, so these parsers need no Typer themselves.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from collections.abc import Callable

_PULL_REQUEST = re.compile(r"(?:refs/pr/)?([1-9]\d*)")


class Part(NamedTuple):
    """Part K of N of the work: the items whose number is K modulo N."""

    index: int
    count: int


def parse_part(text: str | Part) -> Part:
    """'K/N' as ``Part(K, N)``, with 0 <= K < N. A default value goes through as it is."""
    if isinstance(text, Part):
        return text
    index, _, count = text.partition("/")
    if not (index.isdecimal() and count.isdecimal() and int(index) < int(count)):
        raise ValueError(f"expected K/N with 0 <= K < N, got {text!r}")
    return Part(int(index), int(count))


def pull_request(text: str) -> str:
    """A pull request of the Hub, given by its number or its name, as ``refs/pr/N``."""
    return f"refs/pr/{pull_request_number(text)}"


def pull_request_number(text: str) -> int:
    """The number of a pull request of the Hub, given by its number or its name (``refs/pr/N``)."""
    match = _PULL_REQUEST.fullmatch(text)
    if match is None:
        raise ValueError(f"expected a number or refs/pr/N, got {text!r}")
    return int(match[1])


def one_of(choices: tuple[str, ...]) -> Callable[[str], str]:
    """A parser that accepts only ``choices``, and names them otherwise."""

    def parse(value: str) -> str:
        if value not in choices:
            raise ValueError(f"{value!r} is not one of {', '.join(choices)}")
        return value

    return parse
