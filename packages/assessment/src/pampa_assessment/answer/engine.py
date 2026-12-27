"""vLLM adapter. Runs on a GPU node only, so unit coverage excludes the engine."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pampa_assessment import settings
from pampa_assessment.answer.pipeline import Generation

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

GPU_MEMORY_UTILIZATION = 0.90
LARGE_GPU_MIB = 70_000
MEDIUM_GPU_MIB = 35_000


def max_num_seqs(memory_mib: int) -> int:
    """Return how many sequences to decode at once on a GPU of this size."""
    if memory_mib >= LARGE_GPU_MIB:
        return 1024
    if memory_mib >= MEDIUM_GPU_MIB:
        return 512
    return 256


class VllmEngine:  # pragma: no cover
    """Greedy chat generation with vLLM, from a local copy of the model."""

    def __init__(self, model_dir: Path, memory_mib: int) -> None:
        """Load the model once; the prompts share their legend prefix in the cache."""
        from vllm import (
            LLM,
            SamplingParams,
        )

        self._llm = LLM(
            model=str(model_dir),
            dtype=settings.DTYPE,
            max_model_len=settings.MAX_MODEL_LEN,
            max_num_seqs=max_num_seqs(memory_mib),
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            enable_prefix_caching=True,
            seed=0,
        )
        self._params = SamplingParams(
            temperature=0.0,
            repetition_penalty=settings.REPETITION_PENALTY,
            max_tokens=settings.MAX_NEW_TOKENS,
        )

    def generate(self, prompts: Sequence[list[dict[str, str]]]) -> list[Generation]:
        """Answer every chat prompt greedily, in the input order."""
        outputs = self._llm.chat(
            list(prompts),
            self._params,
            use_tqdm=False,
            chat_template_kwargs={"enable_thinking": settings.ENABLE_THINKING},
        )
        return [
            Generation(
                text=output.outputs[0].text,
                finish_reason=str(output.outputs[0].finish_reason),
            )
            for output in outputs
        ]
