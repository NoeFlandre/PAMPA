"""Stand-in for wtpsplit: a sentence ends with a full stop."""

from __future__ import annotations

from typing import Any


class SaT:
    """The sentence splitter."""

    def __init__(self, *_: Any, **__: Any) -> None:
        pass

    def half(self) -> SaT:
        return self

    def to(self, _device: str) -> SaT:
        return self

    def split(self, pages: list[str]) -> list[list[str]]:
        """The sentences of each page."""
        return [[f"{piece.strip()}." for piece in page.split(".") if piece.strip()] for page in pages]
