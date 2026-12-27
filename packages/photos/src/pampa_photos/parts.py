"""A job's part of the shards of a source: part K/N takes the shards whose number is K modulo N."""

from __future__ import annotations

from typing import NamedTuple


class Part(NamedTuple):
    """Part K of N of the shards: those whose number is K modulo N."""

    index: int
    count: int


def parse_part(text: str) -> Part:
    """'K/N' as Part(K, N), with 0 <= K < N; a ValueError otherwise."""
    index, _, parts = text.partition("/")
    if not (parts.isdigit() and index.isdigit() and int(index) < int(parts) and int(parts) > 0):
        raise ValueError(f"expected K/N with 0 <= K < N, got {text!r}")
    return Part(int(index), int(parts))
