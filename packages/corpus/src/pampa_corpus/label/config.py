"""Serving configurations of the two labelling rounds: pinned models, sampling and engine settings.

LFM2.5 is the benchmark's run (greedy, DSpark draft). Gemma is its round's run (sampled, thinking on).
"""

MODEL_ID = "LiquidAI/LFM2.5-2.6B"
MODEL_REVISION = "654f9463ce32b05d0429d76fe1f580b27d4c1ac0"
DRAFT_ID = "LiquidAI/LFM2.5-2.6B-DSpark"
DRAFT_REVISION = "458cedab07d0f7b2b05700c77e1aa463d43d6f04"
MAX_NEW_TOKENS = 4096
MAX_RUNNING_REQUESTS = 64  # speed only: requests the engine runs at once; it does not change the output

SAMPLING = {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS}
# A finished answer that could not be read is asked again with the model card's sampling, not greedily.
LFM_RETRY_SAMPLING = {
    "temperature": 0.1,
    "top_k": 50,
    "repetition_penalty": 1.1,
    "max_new_tokens": MAX_NEW_TOKENS,
}
ENGINE = {
    "dtype": "bfloat16",
    "random_seed": 0,
    "speculative_algorithm": "DSPARK",
    "speculative_draft_attention_backend": "flashinfer",
    "disable_radix_cache": True,
    "mem_fraction_static": 0.75,
}


def engine_kwargs() -> dict[str, object]:
    """Arguments of ``sglang.Engine``: the pinned model and draft, then the benchmark's engine settings."""
    return {
        "model_path": MODEL_ID,
        "revision": MODEL_REVISION,
        "speculative_draft_model_path": DRAFT_ID,
        "speculative_draft_model_revision": DRAFT_REVISION,
        "max_running_requests": MAX_RUNNING_REQUESTS,
        **ENGINE,
    }


GEMMA_ID = "google/gemma-4-E4B-it"
GEMMA_REVISION = "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c"
# Gemma's round: thinking, sampled as its model card says. Special tokens are kept: they mark where the
# thinking ends.
GEMMA_TEMPLATE = {"enable_thinking": True}
GEMMA_SAMPLING = {
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 64,
    "max_new_tokens": MAX_NEW_TOKENS,
    "skip_special_tokens": False,
}
# The other mode the benchmark scores Gemma in: greedy, without thinking.
GEMMA_DIRECT_TEMPLATE: dict[str, object] = {}
GEMMA_DIRECT_SAMPLING = {"temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS, "skip_special_tokens": False}
GEMMA_ENGINE = {"dtype": "bfloat16", "random_seed": 0}  # as its round ran
# Gemma 4's official multi-token-prediction draft, with SGLang's settings for E4B (its Gemma 4 cookbook).
# Not used by any run yet: the speed canary measures it (#149).
GEMMA_DRAFT = {
    "speculative_algorithm": "NEXTN",  # SGLang runs a Gemma 4 assistant draft as FROZEN_KV_MTP
    "speculative_draft_model_path": "google/gemma-4-E4B-it-assistant",
    "speculative_draft_model_revision": "8d0031ea8c2109e2b1e86bb9368a4539b537f80a",
    "speculative_num_steps": 5,
    "speculative_eagle_topk": 1,
    "speculative_num_draft_tokens": 6,
}


def gemma_engine_kwargs() -> dict[str, object]:
    """Arguments of ``sglang.Engine`` for the Gemma round."""
    return {
        "model_path": GEMMA_ID,
        "revision": GEMMA_REVISION,
        "max_running_requests": MAX_RUNNING_REQUESTS,
        **GEMMA_ENGINE,
    }
