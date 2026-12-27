"""The labelling engine, SGLang (`corpus-label`). It refuses to start without a GPU, so no model runs here.

What can be checked is what the labelling jobs give SGLang and read from it: every setting still exists, and
its refusal of a prompt that is too long still reads as the code expects.
"""

import asyncio
from types import SimpleNamespace

import pytest
import sglang
from pampa_corpus.label import config
from pampa_corpus.label.engine import ContextLengthExceededError, SGLangEngine
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs

import tiny_models

ENGINES = [config.engine_kwargs(), config.gemma_engine_kwargs() | config.GEMMA_DRAFT]
SAMPLINGS = [
    config.SAMPLING,
    config.LFM_RETRY_SAMPLING,
    config.GEMMA_SAMPLING,
    config.GEMMA_DIRECT_SAMPLING,
]


@pytest.mark.parametrize("settings", ENGINES, ids=["lfm", "gemma"])
def test_sglang_knows_every_engine_setting(settings):
    assert set(settings) <= set(ServerArgs.__struct_fields__)


@pytest.mark.parametrize("sampling", SAMPLINGS, ids=["lfm", "lfm-retry", "gemma", "gemma-direct"])
def test_sglang_accepts_every_sampling(sampling):
    SamplingParams(**sampling).verify(vocab_size=128_000)


class StandIn:
    """An engine that only runs SGLang's own check of a request's length, for a context of 100 tokens."""

    def __init__(self, **_: object) -> None:
        self.limits = SimpleNamespace(
            context_len=100, num_reserved_tokens=0, allow_auto_truncate=False, validate_total_tokens=True
        )

    async def async_generate(
        self, input_ids: list[int], sampling_params: dict[str, object]
    ) -> dict[str, object]:
        request = SimpleNamespace(sampling_params=sampling_params)
        TokenizerManager._validate_one_request(self.limits, request, input_ids)
        return {"text": "yes"}


@pytest.mark.parametrize(("tokens", "expected"), [(100, (100, 100, None)), (95, (95, 100, 10))])
def test_a_prompt_that_is_too_long_is_reported_as_such(tokens, expected, monkeypatch):
    monkeypatch.setattr(sglang, "Engine", StandIn)
    engine = SGLangEngine({}, {"max_new_tokens": 10})
    assert asyncio.run(engine.generate([1] * 90)) == {"text": "yes"}
    with pytest.raises(ContextLengthExceededError) as raised:
        asyncio.run(engine.generate([1] * tokens))
    error = raised.value
    assert (error.input_tokens, error.context_limit, error.max_new_tokens) == expected


def test_sglang_still_needs_a_gpu(models):
    """When this fails, SGLang runs on a processor: replace the checks above by a labelling run."""
    folder = tiny_models.gemma(models / "gemma")
    with pytest.raises(RuntimeError, match="No accelerator"):
        SGLangEngine({"model_path": str(folder), **config.GEMMA_ENGINE}, config.SAMPLING)
