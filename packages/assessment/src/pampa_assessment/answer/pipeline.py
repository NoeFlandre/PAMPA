"""Turn engine generations into result rows, one per sentence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

import polars as pl

from pampa_assessment.answer.parsing import Prediction, parse_prediction
from pampa_assessment.answer.prompt import (
    TASKS,
    build_messages,
    candidates,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from pampa_assessment.identifiers import Revision
    from pampa_assessment.legend import Legend

TRUNCATED = "length"


@dataclass(frozen=True)
class Generation:
    """Raw text returned by the engine for one prompt."""

    text: str
    finish_reason: str


class Engine(Protocol):  # pragma: no mutate block (signatures only)
    """Anything that answers a batch of chat prompts."""

    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        """Return one generation per prompt, in the same order."""
        ...


@dataclass(frozen=True)
class RunConfig:
    """Everything that must be recorded with each result for reproducibility."""

    model: str
    model_revision: Revision
    source_revision: Revision
    seed: int
    engine: str
    gpu: str
    task: str = "eunis"


def interpret(generation: Generation, valid: frozenset[str]) -> Prediction:
    """Turn a generation into a prediction, treating truncation as an error."""
    if generation.finish_reason == TRUNCATED:
        return Prediction(identifiers=(), invalid=(), error="truncated")
    return parse_prediction(generation.text, valid)


def build_prompts(batch: pl.DataFrame, legend: Legend, task: str = "eunis") -> list[list[dict[str, str]]]:
    """Return the chat prompt of every sentence of the batch, in order."""
    return [build_messages(text, legend, task) for text in batch["text"].to_list()]


def build_rows(
    batch: pl.DataFrame,
    generations: Sequence[Generation],
    legend: Legend,
    config: RunConfig,
    created_at: str,
) -> pl.DataFrame:
    """Return one result row per sentence of the batch."""
    valid = frozenset(c.identifier for c in candidates(legend))
    rows = []
    for sentence, generation in zip(batch.iter_rows(named=True), generations, strict=True):
        prediction = interpret(generation, valid)
        gold_codes = list(sentence["gold_codes"])
        rows.append(
            {
                "id": sentence["id"],
                "text": sentence["text"],
                "region": sentence["region"],
                "polygon_id": sentence["polygon_id"],
                "cell": sentence["cell"],
                "lat": sentence["lat"],
                "lon": sentence["lon"],
                "round": int(sentence["round"]),
                "position": int(sentence["position"]),
                "gold_codes": gold_codes,
                "gold_identifiers": sorted(legend.identifiers_for_codes(gold_codes)),
                "raw_output": generation.text,
                "finish_reason": generation.finish_reason,
                "predicted": list(prediction.identifiers),
                "invalid": list(prediction.invalid),
                "parse_error": prediction.error or "",
                "prompt_version": TASKS[config.task][0],
                "model": config.model,
                "model_revision": config.model_revision,
                "source_revision": config.source_revision,
                "seed": config.seed,
                "engine": config.engine,
                "gpu": config.gpu,
                "created_at": created_at,
            },
        )
    return pl.DataFrame(rows, schema=RESULT_SCHEMA)


RESULT_SCHEMA = {
    "id": pl.String,
    "text": pl.String,
    "region": pl.String,
    "polygon_id": pl.String,
    "cell": pl.String,
    "lat": pl.Float64,
    "lon": pl.Float64,
    "round": pl.Int64,
    "position": pl.Int64,
    "gold_codes": pl.List(pl.Int64),
    "gold_identifiers": pl.List(pl.String),
    "raw_output": pl.String,
    "finish_reason": pl.String,
    "predicted": pl.List(pl.String),
    "invalid": pl.List(pl.String),
    "parse_error": pl.String,
    "prompt_version": pl.String,
    "model": pl.String,
    "model_revision": pl.String,
    "source_revision": pl.String,
    "seed": pl.Int64,
    "engine": pl.String,
    "gpu": pl.String,
    "created_at": pl.String,
}
