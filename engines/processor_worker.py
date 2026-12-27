"""Loaded by vLLM in its worker (conftest.py): two corrections to Triton's build for processors.

- It writes the instructions of the processor's model, even those that the machine hides. GitHub hides AVX-512
  on some of its EPYC 9V74, and the worker then dies of an illegal instruction. Here it writes only what runs.
- Its compiler crashes on the kernel for top-k and top-p when there is no AVX-512: PyTorch does that work.
"""

import re

from triton.backends.cpu.compiler import CPUBackend
from vllm.v1.sample.ops import topk_topp_sampler

topk_topp_sampler.HAS_TRITON = False
_make_llir = CPUBackend.make_llir


def _for_this_machine(self: CPUBackend, *args: object) -> str:
    """The code of a kernel, where each function names the instructions that the machine has."""
    has = ",".join(f"+{feature}" for feature in sorted(self.cpu_features))
    target = f'"target-cpu"="x86-64" "target-features"="{has}"'
    code = _make_llir(self, *args)
    # After the other attributes of the function, and before its debug information.
    return re.sub(r"^(define .*?)((?: !\w+ !\d+)* \{)$", rf"\1 {target}\2", code, flags=re.MULTILINE)


CPUBackend.make_llir = _for_this_machine


class ProcessorWorker:
    """Adds nothing to vLLM's worker: naming it is how vLLM loads this module there."""
