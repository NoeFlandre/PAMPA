"""Loaded by vLLM in its worker (conftest.py): top-k and top-p in PyTorch, and not in a Triton kernel.

Triton's compiler for processors crashes on that kernel when the processor has no AVX-512, as in CI at times.
"""

from vllm.v1.sample.ops import topk_topp_sampler

topk_topp_sampler.HAS_TRITON = False


class ProcessorWorker:
    """Adds nothing to vLLM's worker: naming it is how vLLM loads this module there."""
