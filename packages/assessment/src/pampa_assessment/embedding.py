"""Embed the sample sentences the corpus stores no vector for, with the corpus's model.

The corpus embeds the sentences one labelling round kept, so other samples (the land
use = no pools, the Gemma round's own sentences) miss some vectors. They are embedded
here with the same model, prompt and token limit. A canary re-embeds stored texts
first: the fresh vectors must match the stored ones.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, TypedDict

import numpy as np
import polars as pl
from pampa_common.log import counted, stage
from pampa_common.vectors import unit_rows

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from pathlib import Path

    Encode = Callable[[Sequence[str]], np.ndarray]

MODEL_ID = "microsoft/harrier-oss-v1-0.6b"
MODEL_REVISION = "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"  # the revision that embedded the corpus
PROMPT = "Instruct: Identify the land use or land cover described\nQuery: "
MAX_TOKENS = 512
CANARY_SIZE = 1_000
# The corpus's own re-embedding check: every stored vector found again.
CANARY_MIN_COSINE = 0.99
CANARY_MEAN_COSINE = 0.999
BATCH = 50_000


class Canary(TypedDict):
    """What the check on stored texts found: how many, and how close the fresh vectors are."""

    model: str
    canary_rows: int
    canary_min_cosine: float | None
    canary_mean_cosine: float | None


class Embedded(Canary):
    """The record of a run: its check, and how many texts it embedded."""

    embedded: int


def missing_texts(sample: pl.DataFrame, vectors: pl.DataFrame) -> pl.DataFrame:
    """Return one ``id`` and ``text`` per distinct sample text with no stored vector."""
    covered = sample.join(vectors.select("id"), on="id")["text"].unique()
    return (
        sample.filter(~pl.col("text").is_in(covered.implode()))
        .unique("text", keep="first", maintain_order=True)
        .select("id", "text")
    )


def canary_rows(sample: pl.DataFrame, vectors: pl.DataFrame) -> pl.DataFrame:
    """Return up to ``CANARY_SIZE`` stored rows with their text, the first in id order."""
    return (
        vectors.join(sample.select("id", "text"), on="id")
        .unique("text", keep="first")
        .sort("id")
        .head(CANARY_SIZE)
    )


def cosines(stored: np.ndarray, fresh: np.ndarray) -> np.ndarray:
    """Return the cosine of each stored vector with its fresh one."""
    return (unit_rows(stored.astype(np.float32)) * unit_rows(fresh.astype(np.float32))).sum(axis=1)


def canary_passes(found: np.ndarray) -> bool:
    """Return True when the fresh vectors match the stored ones closely enough."""
    if found.size == 0:
        return True
    return bool(found.min() >= CANARY_MIN_COSINE and found.mean() >= CANARY_MEAN_COSINE)


def as_rows(ids: Sequence[str], matrix: np.ndarray, like: pl.DataFrame) -> pl.DataFrame:
    """Return ``id`` and ``vector`` rows in the schema of the stored ``like``."""
    vectors = pl.Series("vector", matrix.astype(np.float32))
    frame = pl.DataFrame({"id": list(ids)}).with_columns(vectors)
    if "vector" in like.columns:
        frame = frame.cast(dict(like.schema))
    return frame


def embed_missing(
    sample: pl.DataFrame, vectors: pl.DataFrame, encode: Encode, batch: int = BATCH
) -> tuple[pl.DataFrame, Embedded]:
    """Return the vectors with every missing sample text added, and the run's record.

    Raises ``RuntimeError`` when the canary fails, before anything new is embedded.
    """
    record = run_canary(sample, vectors, encode)
    missing = missing_texts(sample, vectors)
    parts = [vectors] if "vector" in vectors.columns else []
    for start in counted(range(0, missing.height, batch), f"batches of {batch:,} texts embedded"):
        chunk = missing.slice(start, batch)
        texts = chunk["text"].to_list()
        parts.append(as_rows(chunk["id"].to_list(), encode(texts), vectors))
    filled = pl.concat(parts, how="vertical") if parts else vectors
    return filled, {**record, "embedded": missing.height}


@stage("check of the encoder on stored vectors")
def run_canary(sample: pl.DataFrame, vectors: pl.DataFrame, encode: Encode) -> Canary:
    """Re-embed stored texts; return the record, or raise when they do not match."""
    canary = canary_rows(sample, vectors)
    found = np.array([], dtype=np.float32)
    if canary.height:
        stored = np.asarray(canary["vector"].to_list(), dtype=np.float32)
        found = cosines(stored, encode(canary["text"].to_list()))
    record: Canary = {
        "model": MODEL_ID,
        "canary_rows": canary.height,
        "canary_min_cosine": float(found.min()) if found.size else None,
        "canary_mean_cosine": float(found.mean()) if found.size else None,
    }
    if not canary_passes(found):
        msg = f"canary failed: {record}"
        raise RuntimeError(msg)
    return record


class VllmEncoder:  # pragma: no cover
    """The corpus's embedding model through vLLM, from a local copy."""

    def __init__(self, model_dir: Path, max_tokens: int = MAX_TOKENS) -> None:
        """Load the model once; texts are cut at ``max_tokens``.

        GPUs without bfloat16 (before Ampere) run it in float32, as the corpus did.
        """
        import torch
        from vllm import LLM

        bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        self._llm = LLM(
            model=str(model_dir),
            runner="pooling",
            dtype="bfloat16" if bf16 else "float32",
            max_model_len=max_tokens,
            seed=0,
        )
        self._max_tokens = max_tokens

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        """Return the L2-normalised vector of each text, with the corpus's prompt.

        The texts are tokenised and cut to the token limit as sentence-transformers
        does, then given to vLLM as token ids.
        """
        tokenizer = self._llm.get_tokenizer()
        ids = tokenizer(
            [PROMPT + text for text in texts],
            truncation=True,
            max_length=self._max_tokens,
        )["input_ids"]
        outputs = self._llm.embed([{"prompt_token_ids": row} for row in ids], use_tqdm=False)
        matrix = np.asarray([o.outputs.embedding for o in outputs], dtype=np.float32)
        return unit_rows(matrix)
