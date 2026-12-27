"""What every engine check shares: no network, and what vLLM needs to run on a normal processor."""

import os
from collections.abc import Callable
from pathlib import Path

import pytest

os.environ.update(
    HF_HUB_OFFLINE="1",  # a model that is not one of tiny_models.py is an error
    CUDA_VISIBLE_DEVICES="",  # the same checks on a machine with a GPU
    VLLM_CPU_KVCACHE_SPACE="1",  # gigabytes
    TORCH_COMPILE_DISABLE="1",  # compiling a tiny model takes longer than all its answers
)


@pytest.fixture(scope="session")
def models(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The folder the tiny models are written to."""
    return tmp_path_factory.mktemp("models")


@pytest.fixture(scope="session")
def vllm_on_processor() -> Callable[..., None]:
    """Make the jobs' code load vLLM with three settings for a processor, and any more given to the fixture.

    Two avoid kernels that take minutes to compile there: those of the warm-up, which the jobs' requests do
    not need, and the sampler's in bfloat16. The third avoids one that does not compile (processor_worker.py).
    Every other setting is the one the jobs give.
    """
    import vllm

    load = vllm.LLM

    def on_processor(**more: object) -> None:
        settings = {
            "dtype": "float32",
            "kernel_config": {"enable_jit_warmup": False},
            "worker_extension_cls": "processor_worker.ProcessorWorker",
            **more,
        }
        vllm.LLM = lambda **given: load(**given | settings)

    on_processor()
    return on_processor
