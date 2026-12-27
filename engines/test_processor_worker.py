"""What `processor_worker.py` corrects in Triton's build for processors (`assessment`)."""

import re

import pytest
import torch
import triton
import triton.language as tl
from triton._C.libtriton import cpu

import processor_worker  # noqa: F401  it corrects Triton when it is imported


@triton.jit
def double(numbers, doubled, size: tl.constexpr):
    places = tl.arange(0, size)
    tl.store(doubled + places, tl.load(numbers + places) * 2)


@pytest.fixture
def no_avx512(monkeypatch):
    """A machine that hides the AVX-512 of its processor, as GitHub's do at times."""
    monkeypatch.setattr(cpu.llvm, "get_cpu_features", lambda: {"avx2", "fma"})


def test_a_kernel_uses_only_the_instructions_that_the_machine_has(no_avx512, tmp_path, monkeypatch):
    monkeypatch.setattr(triton.knobs.cache, "dir", str(tmp_path))
    numbers, doubled = torch.arange(64.0), torch.zeros(64)
    double[(1,)](numbers, doubled, size=64)
    assert torch.equal(doubled, numbers * 2)
    (assembly,) = tmp_path.rglob("*.asm")
    assert not re.search(r"%zmm|%k[1-7]", assembly.read_text())  # the registers of AVX-512
