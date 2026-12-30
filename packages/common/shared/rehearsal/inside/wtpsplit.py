"""Stand-in for SaT: a sentence ends after a full stop and its space, or at the end of a line."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Iterator


class SaT:
    """The sentence splitter. It loads folders only: a name would take the newest version of the Hub."""

    def __init__(self, folder: str, tokenizer_name_or_path: str) -> None:
        assert all(Path(path).is_dir() for path in (folder, tokenizer_name_or_path))

    def to(self, device: str) -> SaT:
        assert device in {"cpu", "cuda"}
        return self

    def split(self, texts: list[str], *, split_on_input_newlines: bool) -> Iterator[list[str]]:
        assert isinstance(texts, list)
        for text in texts:
            lines = text.split("\n") if split_on_input_newlines else [text]
            yield [sentence for line in lines for sentence in re.split(r"(?<=\. )", line) if sentence]
