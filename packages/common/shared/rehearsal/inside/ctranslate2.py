"""Stand-in for CTranslate2: a translation is the source in capitals."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import standins


class Translator:
    """Translates batches of tokens."""

    def __init__(self, model: str, device: str, compute_type: str) -> None:
        assert (device, compute_type) == ("cuda", "float16")
        standins.need_gpu()
        assert (Path(model) / "model.bin").is_file(), f"no converted model in {model}"

    def translate_batch(
        self, sources: list[list[str]], target_prefix: list[list[str]], **_: Any
    ) -> list[Any]:
        """The target language's token, then the source's own characters in capitals."""
        standins.compute(["".join(tokens) for tokens in sources])
        return [
            SimpleNamespace(hypotheses=[[*prefix, *(t.upper() for t in tokens[1:-1])]])
            for tokens, prefix in zip(sources, target_prefix, strict=True)
        ]
