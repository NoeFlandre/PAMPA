"""Label distinct texts through an engine: one request per text, as the benchmark's node runner made them."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pampa_common.log import Count

from pampa_corpus.label.config import MAX_RUNNING_REQUESTS
from pampa_corpus.label.engine import ContextLengthExceededError
from pampa_corpus.label.records import (
    Answer,
    Generation,
    from_sglang,
    input_too_long_failure,
    rule_decided_no,
)
from pampa_corpus.label.text import has_no_letters


@dataclass(frozen=True, slots=True)
class Item:
    """One text to label, with its prompt already tokenized."""

    key: str  # the text's sha256
    text: str
    input_ids: list[int]


class AsyncEngine(Protocol):
    """An engine that generates one answer from prompt token ids."""

    async def generate(self, input_ids: list[int]) -> Answer:
        """One answer from prompt token ids."""
        ...


async def label(
    engine: AsyncEngine, items: Sequence[Item], window: int = MAX_RUNNING_REQUESTS
) -> list[Generation]:
    """One generation per item, in input order, with at most ``window`` requests in flight."""
    gate = asyncio.Semaphore(window)

    async def one(item: Item) -> Generation:
        async with gate:
            made = await _one(engine, item)
        count.add()
        return made

    count = Count("texts labelled", len(items))
    generations = list(await asyncio.gather(*(one(item) for item in items)))
    count.finish()
    return generations


async def _one(engine: AsyncEngine, item: Item) -> Generation:
    if has_no_letters(item.text):
        return rule_decided_no(item.key, len(item.input_ids))
    try:
        output = await engine.generate(item.input_ids)
    except ContextLengthExceededError as exc:
        return input_too_long_failure(item.key, exc.input_tokens, exc.context_limit, exc.max_new_tokens)
    return from_sglang(item.key, output, len(item.input_ids))
