"""The file names and Parquet footer metadata every published PAMPA table shares.

See ``docs/vocabulary.md``: a viewer folder's files are named as the Hub names its own shards, and a derived
table says in its footer which model, at which commit, and which code made it.
"""

from __future__ import annotations

import os
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_MODEL = re.compile(r"^[\w.-]+/[\w.-]+$")
# The one short name of each model: in folder names, config names and the `captioner` column.
MODEL_ALIASES = {
    "gemma4": "google/gemma-4-E4B-it",
    "lfm25": "LiquidAI/LFM2.5-2.6B",
    "lfm3_vl": "LiquidAI/LFM3-VL-2B",
}
_OTHER_WRITERS = frozenset({b"geo", b"pandas", b"huggingface"})  # GeoParquet, pandas, datasets


def shard_file(index: int, count: int) -> str:
    """File name of shard ``index`` of ``count``, e.g. 41 of 198 -> ``train-00041-of-00198.parquet``."""
    if not 0 <= index < count:
        msg = f"shard index {index} is outside 0..{count - 1}"
        raise ValueError(msg)
    return f"train-{index:05d}-of-{count:05d}.parquet"


def provenance(*, model: str, model_revision: str, code_commit: str, **extra: str) -> dict[bytes, bytes]:
    """Footer metadata of a derived table: the model (a Hub id), its commit, the code commit, then `extra`.

    A branch or a tag is refused, since it moves: the footer must still name what made the values later.
    """
    if not _MODEL.match(model):
        msg = f"model must be a Hub repo id, got {model!r}"
        raise ValueError(msg)
    for field, value in (("model_revision", model_revision), ("code_commit", code_commit)):
        if not _COMMIT.match(value):
            msg = f"{field} must be a commit hash, got {value!r}"
            raise ValueError(msg)
    fields = {"model": model, "model_revision": model_revision, "code_commit": code_commit, **extra}
    return {key.encode(): value.encode() for key, value in fields.items()}


def code_commit(environ: Mapping[str, str] = os.environ) -> str:
    """The commit of the code that runs, as the job exports it in ``CODE_COMMIT`` (``shared/image.sh``)."""
    commit = environ.get("CODE_COMMIT", "")
    if not _COMMIT.match(commit):
        msg = f"CODE_COMMIT must be the commit the job runs, got {commit!r}"
        raise ValueError(msg)
    return commit


def read_provenance(footer: Mapping[bytes, bytes]) -> dict[str, str]:
    """The `provenance` fields of a footer, as text.

    Keys other writers add (``geo``, ``pandas``, ``huggingface``, ``ARROW:schema``) are left out.
    """
    return {
        key.decode(): value.decode()
        for key, value in footer.items()
        if not key.startswith(b"ARROW:") and key not in _OTHER_WRITERS
    }


def glossary(aliases: Sequence[str]) -> str:
    """A card's sentence fragment naming each alias's model, linked to its Hub page."""
    named = [
        f"`{alias}` is [`{MODEL_ALIASES[alias]}`](https://huggingface.co/{MODEL_ALIASES[alias]})"
        for alias in aliases
    ]
    return named[0] if len(named) == 1 else ", ".join(named[:-1]) + " and " + named[-1]
