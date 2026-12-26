"""What the stand-ins of the models share: one text always gives one answer."""

from __future__ import annotations

import hashlib
import os
import signal
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def need_gpu() -> None:
    """Fail as the real libraries do when a job forgot its GPU, or its container the driver (--nv)."""
    if not os.environ.get("REHEARSAL_GPU", "1"):
        raise RuntimeError("no CUDA GPU is available")


def compute(said: object = "") -> None:
    """End here when the test asked for it: the job is killed, or the engine fails on what it was `said`.

    See `Cluster.lose_next_gpu_job` and `Cluster.crash_gpu_jobs`.
    """
    root = Path(os.environ["REHEARSAL_ROOT"])
    if (root / "lose-gpu-job").exists():
        (root / "lose-gpu-job").unlink()
        os.killpg(os.getpgrp(), signal.SIGKILL)
    crashing = root / "crash-gpu-jobs"
    bad = crashing.read_text() if crashing.exists() else ""
    if bad and bad in str(said):
        raise RuntimeError(f"the engine died on {bad!r}")


def need_model(folder: str | Path) -> None:
    """Fail when a local model folder holds nothing. A Hub name is fine."""
    path = Path(folder)
    if path.is_absolute() and not any(path.iterdir()):
        raise FileNotFoundError(f"no model files in {folder}")


def vector(text: str, size: int) -> np.ndarray:
    """A unit vector made from the text's hash."""
    seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "big")
    drawn = np.random.default_rng(seed).normal(size=size).astype(np.float32)
    return drawn / np.linalg.norm(drawn)


def codes(text: str) -> list[int]:
    """Token ids: one per character."""
    return [ord(character) for character in text]


def text(ids: list[int]) -> str:
    """The text of token ids."""
    return "".join(map(chr, ids))


def completion(answer: str) -> SimpleNamespace:
    """One finished generation, as vLLM returns it."""
    output = SimpleNamespace(text=answer, token_ids=codes(answer), finish_reason="stop")
    return SimpleNamespace(outputs=[output])


class Tokenizer:
    """A tokenizer whose tokens are characters."""

    pad_token_id = 0
    src_lang = ""

    def apply_chat_template(self, conversation: list[dict[str, object]], **_: object) -> str:
        """The conversation's text between two marks."""
        return "<user>" + "".join(str(turn["content"]) for turn in conversation) + "<assistant>"

    def encode(self, sentence: str, **_: object) -> list[int]:
        """Token ids of a text."""
        return codes(sentence)

    def decode(self, ids: list[int], **_: object) -> str:
        """The text of token ids, special ones left out."""
        return text([i for i in ids if i > 2])  # noqa: PLR2004 (1 and 2 are the marks below)

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        """Tokens are characters."""
        return [chr(i) for i in ids]

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        """A language's token (`eng_Latn`) is special, a character is not."""
        return [ord(token) if len(token) == 1 else 1 for token in tokens]
