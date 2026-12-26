"""Stand-in for SGLang: it thinks, then says yes to a prompt that names a forest and no to any other."""

from __future__ import annotations

from typing import Any

import standins

GEMMA_TOP_K = 64  # only Gemma's requests set it: how the stand-in tells the two models apart


class Engine:
    """An offline engine that answers at once."""

    def __init__(self, **_: Any) -> None:
        standins.need_gpu()

    async def async_generate(
        self, *, input_ids: list[int], sampling_params: dict[str, Any]
    ) -> dict[str, Any]:
        """One generation with its counts."""
        assert sampling_params["max_new_tokens"]
        sentence = standins.text(input_ids).rpartition("TARGET SENTENCE:")[2]
        answer = "yes" if "forest" in sentence.lower() else "no"
        gemma = sampling_params.get("top_k") == GEMMA_TOP_K
        opened, closed = ("<|channel>", "<channel|>") if gemma else ("", "</think>")
        return {
            "text": f"{opened}thinking{closed}{answer}",
            "meta_info": {"finish_reason": {"type": "stop"}, "completion_tokens": 3},
        }

    def shutdown(self) -> None:
        """Release the GPU."""
