"""Stand-in for PyTorch: tensors are NumPy arrays, and there is a GPU when the job asked for one."""

from __future__ import annotations

import contextlib
import os
from types import SimpleNamespace
from typing import Any

import numpy as np

bfloat16, float16, float32, long = "bfloat16", np.float16, np.float32, np.int64


class OutOfMemoryError(RuntimeError):
    """The GPU's memory is full. It never is here."""


class Tensor:
    """An array with the few methods the jobs call on their tensors."""

    def __init__(self, array: Any, device: str = "cpu") -> None:
        assert device == "cpu" or _gpu(), "no CUDA GPU is available"
        self.array = np.asarray(array)

    def to(self, *_: Any, **__: Any) -> Tensor:
        return self

    cpu = float = half = eval = detach = to

    def numpy(self) -> np.ndarray:
        return self.array

    def tolist(self) -> list[Any]:
        return self.array.tolist()

    def exp(self) -> Tensor:
        return Tensor(np.exp(self.array))

    def __float__(self) -> float:
        return float(self.array)

    @property
    def T(self) -> Tensor:  # noqa: N802 (PyTorch's name)
        return Tensor(self.array.T)

    def __matmul__(self, other: Tensor) -> Tensor:
        return Tensor(self.array.astype(np.float32) @ other.array.astype(np.float32))

    def __add__(self, other: int) -> Tensor:
        return Tensor(self.array + other)

    def __getitem__(self, at: Any) -> Tensor:
        return Tensor(self.array[at])

    def topk(self, k: int, dim: int) -> SimpleNamespace:
        order = np.argsort(-self.array, axis=dim, kind="stable")[:, :k]
        return SimpleNamespace(
            indices=Tensor(order), values=Tensor(np.take_along_axis(self.array, order, dim))
        )

    def gather(self, dim: int, index: Tensor) -> Tensor:
        return Tensor(np.take_along_axis(self.array, index.array, dim))


def _gpu() -> bool:
    return bool(os.environ.get("REHEARSAL_GPU", "1"))  # a container without --nv sees no GPU


tensor = from_numpy = Tensor
device = str


def cat(tensors: list[Tensor], dim: int) -> Tensor:
    return Tensor(np.concatenate([one.array for one in tensors], axis=dim))


def no_grad() -> contextlib.AbstractContextManager[None]:
    return contextlib.nullcontext()


inference_mode = no_grad
cuda = SimpleNamespace(
    is_available=_gpu,
    is_bf16_supported=lambda **_: True,
    device_count=lambda: 1,
    get_device_name=lambda: "NVIDIA L40S",
    get_device_capability=lambda: (8, 9),
    empty_cache=lambda: None,
)
nn = SimpleNamespace(Embedding=None, Linear=None)
