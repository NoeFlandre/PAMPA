"""Stand-in for vLLM: every prompt gets an answer made from its text."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import standins

ANSWER = "1"  # what a chat answers: a test gives another one with `Cluster.configure`


class SamplingParams(SimpleNamespace):
    """The settings of a generation, kept as given."""


class _Tokenizer(standins.Tokenizer):
    def __call__(self, texts: list[str], **_: Any) -> dict[str, list[list[int]]]:
        return {"input_ids": [standins.codes(one) for one in texts]}


class LLM:
    """An engine that answers at once."""

    def __init__(self, model: str, **_: Any) -> None:
        standins.need_gpu()
        standins.need_model(model)

    def get_tokenizer(self) -> _Tokenizer:
        return _Tokenizer()

    def generate(self, inputs: list[dict[str, Any]], params: list[SamplingParams], **_: Any) -> list[Any]:
        assert len(inputs) == len(params)
        standins.compute([one.get("prompt") for one in inputs])
        return [standins.completion(f"A forest of {n} trees, seen from above.") for n in range(len(inputs))]

    def chat(self, prompts: list[Any], _params: SamplingParams, **_: Any) -> list[Any]:
        standins.compute(prompts)
        return [standins.completion(ANSWER) for _ in prompts]

    def embed(self, inputs: list[dict[str, list[int]]], **_: Any) -> list[Any]:
        texts = [standins.text(one["prompt_token_ids"]) for one in inputs]
        standins.compute(texts)
        vectors = [standins.vector(text, 1024) for text in texts]
        return [SimpleNamespace(outputs=SimpleNamespace(embedding=vector)) for vector in vectors]
