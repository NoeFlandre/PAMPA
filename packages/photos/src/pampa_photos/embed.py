"""SigLIP2 image embeddings of the recovered photos, stored as Parquet next to the photo shards.

Model: google/siglip2-base-patch16-224 (768 dimensions), run in bfloat16 on the GPU when there is one
(CPU otherwise), L2-normalised.
Each photo shard data/<source>/shard-NNNNN.parquet gets an embedding shard
embeddings/<source>/shard-NNNNN.parquet, with one row per photo that has an image:
platform, photo_id, vector. A shard that already has its embedding file is skipped,
so the job resumes from the Hub. Several jobs can share a source: --part K/N takes the shards
whose number is K modulo N, and --budget-minutes stops before starting a shard once the budget is spent,
so a short job flushes its commit before its walltime.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos embed --source mapillary
"""

from __future__ import annotations

import io
from concurrent.futures import ThreadPoolExecutor
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pyarrow as pa
from pampa_common.log import say
from PIL import Image, ImageFile

from pampa_photos import hub, shards
from pampa_photos.config import work_root
from pampa_photos.schema import VECTOR, stamped

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

    from pampa_photos.hub import HubApi, HubFs

MODEL = "google/siglip2-base-patch16-224"
REVISION = "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"  # the revision that embedded and scored the photos
DIM = 768
BATCH = 32
DECODE_WORKERS = 4
EMBED_COMMIT_BYTES = 50_000_000
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field(VECTOR, pa.list_(pa.float32(), DIM)),
    ],
    metadata={b"model": MODEL.encode(), b"normalised": b"true"},
)


class Encoder(Protocol):  # pragma: no mutate block (signatures only)
    """Maps a list of RGB images to one row of DIM features per image."""

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """One unit-length embedding per image, as rows of an array."""


class SiglipEncoder:  # pragma: no cover
    """SigLIP2 image encoder in bfloat16, on the first CUDA device when there is one, else on CPU."""

    def __init__(self, name: str = MODEL, revision: str = REVISION) -> None:
        import torch
        from transformers import AutoModel, AutoProcessor

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._processor = AutoProcessor.from_pretrained(name, revision=revision)
        self._model = (
            AutoModel.from_pretrained(name, revision=revision, dtype=torch.bfloat16).eval().to(self._device)
        )

    def __call__(self, images: list[Image.Image]) -> np.ndarray:
        """One unit-length embedding per image, as rows of an array."""
        pixels = self._processor(images=images, return_tensors="pt")["pixel_values"]
        with self._torch.inference_mode():
            features = self._model.get_image_features(
                pixel_values=pixels.to(self._device, self._torch.bfloat16)
            )
        return features.pooler_output.float().cpu().numpy()


def _decode_truncated_photos() -> None:
    """Some photos on the Hub are cut short: decode what there is, instead of failing a whole worker batch."""
    setattr(ImageFile, "LOAD_TRUNCATED_IMAGES", True)  # noqa: B010 -- PIL reads this flag on each load


_decode_truncated_photos()


def decode(image: bytes) -> Image.Image:
    """The photo as an RGB image."""
    return Image.open(io.BytesIO(image)).convert("RGB")


# What PIL raises on bytes it cannot read: a broken header or pixels, or a size no photo has.
UNREADABLE = (OSError, ValueError, SyntaxError, Image.DecompressionBombError)


def readable(image: bytes) -> Image.Image | None:
    """The photo as an RGB image, or None when its bytes cannot be read: it must not stop a job."""
    try:
        return decode(image)
    except UNREADABLE:
        return None


def normalise(features: np.ndarray) -> np.ndarray:
    """Each row scaled to unit length (a zero row stays zero)."""
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.clip(norms, 1e-12, None)


def ok_photos(table: pa.Table) -> list[tuple[str, str, bytes]]:
    """(platform, photo_id, image bytes) of the photos of a shard that have an image."""
    images = table["image"].to_pylist()
    return [
        (p, i, image["bytes"])
        for p, i, s, image in zip(
            table["platform"].to_pylist(),
            table["photo_id"].to_pylist(),
            table["status"].to_pylist(),
            images,
            strict=True,
        )
        if s == "ok" and image is not None
    ]


def readable_photos(
    photos: list[tuple[str, str, bytes]], each: Callable[..., Iterable[Image.Image | None]] = map
) -> list[tuple[str, str, Image.Image]]:
    """(platform, photo_id, image) of the readable photos, decoded with ``each``, such as a pool's ``map``."""
    images = each(readable, [data for _, _, data in photos])
    return [(p, i, image) for (p, i, _), image in zip(photos, images, strict=True) if image is not None]


def encode_photos(
    encoder: Encoder, photos: list[tuple[str, str, bytes]]
) -> tuple[list[tuple[str, str]], np.ndarray]:
    """(platform, photo_id) of the readable photos and their unit-length features, shape (photos, DIM).

    The features are computed at most BATCH images at a time. The images of a batch are decoded in parallel
    threads, and the features are the same as decoding one by one.
    """
    keys: list[tuple[str, str]] = []
    batches = [np.zeros((0, DIM), dtype=np.float32)]
    with ThreadPoolExecutor(max_workers=DECODE_WORKERS) as pool:
        for start in range(0, len(photos), BATCH):
            batch = readable_photos(photos[start : start + BATCH], pool.map)
            if batch:
                keys += [(platform, i) for platform, i, _ in batch]
                batches.append(normalise(encoder([image for *_, image in batch]).astype(np.float32)))
    return keys, np.concatenate(batches)


def embed_table(encoder: Encoder, table: pa.Table) -> pa.Table:
    """The embedding table of one photo shard, with one row per photo that has a readable image."""
    keys, vectors = encode_photos(encoder, ok_photos(table))
    embedding = pa.FixedSizeListArray.from_arrays(pa.array(vectors.ravel(), pa.float32()), DIM)
    columns = {
        "platform": [p for p, _ in keys],
        "photo_id": [i for _, i in keys],
        VECTOR: embedding,
    }
    return stamped(pa.table(columns, schema=SCHEMA), model=MODEL, model_revision=REVISION)


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    encoder: Encoder,
    work: Path,
    *,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
    reverse: bool = False,
) -> int:
    """Embed every photo shard of `source` in `part` that has no embedding file yet.

    Shards are taken in order, or from the last one back when `reverse` is set, so two jobs on one part meet
    in the middle. No new shard starts once `budget_s` seconds have passed (None: no limit).
    Returns the count.
    """

    def build(paths: list[str]) -> list[pa.Table]:
        return [
            embed_table(encoder, hub.read_columns(fs, p, ["platform", "photo_id", "status", "image"]))
            for p in paths
        ]

    return shards.run_shards(
        api,
        source,
        build=build,
        listing=f"data/{source}/",
        out_folder="embeddings",
        work=work,
        label=f"embeddings {source}",
        verb="embedded",
        commit_bytes=EMBED_COMMIT_BYTES,
        part=part,
        budget_s=budget_s,
        reverse=reverse,
    )


def main(
    *,
    source: str,
    part: tuple[int, int] = (0, 1),
    budget_minutes: float | None = None,
    reverse: bool = False,
) -> None:
    """Embed the photo shards that have no embedding yet."""
    api, fs = hub.connect()
    budget_s = None if budget_minutes is None else budget_minutes * 60
    embedded = run(
        api, fs, source, SiglipEncoder(), work_root(), part=part, budget_s=budget_s, reverse=reverse
    )
    say(f"{source}: {embedded} shards embedded")
