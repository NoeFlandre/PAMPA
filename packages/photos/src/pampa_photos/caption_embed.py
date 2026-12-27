"""Harrier embeddings of the captions, stored as Parquet next to the caption shards.

Model: microsoft/harrier-oss-v1-0.6b (1,024 dimensions, last-token pooling), in bfloat16 on a
GPU when possible (float32 otherwise). The PAMPA Corpus instruction goes in front of each caption.
Each embedding is L2-normalised and stored as float16. Each caption shard
captions/<model>/<source>/shard-NNNNN.parquet gets caption_embeddings/<model>/<source>/shard-NNNNN.parquet,
with one row per caption: platform, photo_id, vector. A shard that already has its embedding
file is skipped, so the job resumes from the Hub.

Run:  HF_TOKEN=... PHOTOS_WORK=... python -m pampa_photos caption-embed --source mapillary
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from pampa_common.log import say

from pampa_photos import caption, hub, layout, shards
from pampa_photos.config import work_root
from pampa_photos.embed import normalise
from pampa_photos.g5k.worksite import WorkSite
from pampa_photos.schema import VECTOR, stamped

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from pampa_photos.hub import HubApi, HubFs

MODEL, REVISION = (Path(__file__).parent / "harrier.txt").read_text(encoding="utf-8").strip().split("@")
INSTRUCTION = "Instruct: Identify the land use or land cover described\nQuery: "
DIM = 1024
BATCH = 32
MAX_TOKENS = 4096  # a caption is at most 4,096 tokens, the caption budget
COMMIT_BYTES = 200_000_000
SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field(VECTOR, pa.list_(pa.float16(), DIM)),
    ],
    metadata={b"model": MODEL.encode(), b"normalised": b"true", b"instruction": INSTRUCTION.encode()},
)


class Encoder(Protocol):  # pragma: no mutate block (signatures only)
    """Maps a list of texts to one row of DIM features per text."""

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One unit-length embedding per text, as rows of an array."""


class HarrierEncoder:
    """Harrier with transformers: left-padded batches, last-token pooling, bfloat16 on a GPU when possible."""

    def __init__(self, name: str = MODEL, revision: str = REVISION) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.tokenizer: Any = AutoTokenizer.from_pretrained(
            name, revision=revision, padding_side="left"
        )  # stubs: maybe None
        cuda = torch.cuda.is_available()
        dtype = torch.bfloat16 if cuda and torch.cuda.is_bf16_supported() else torch.float32
        self.model = AutoModel.from_pretrained(name, revision=revision, dtype=dtype).eval()
        self.device = "cuda" if cuda else "cpu"
        self.model.to(self.device)

    def __call__(self, texts: list[str]) -> np.ndarray:
        """One unit-length embedding per text, as rows of an array."""
        out = []
        for start in range(0, len(texts), BATCH):
            batch = self.tokenizer(
                texts[start : start + BATCH],
                max_length=MAX_TOKENS,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(self.device)
            with self.torch.no_grad():
                hidden = self.model(**batch).last_hidden_state
            out.append(hidden[:, -1].float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros((0, DIM), dtype=np.float32)


def instructed(captions: Sequence[str]) -> list[str]:
    """Each caption with the corpus instruction in front of it."""
    return [INSTRUCTION + caption for caption in captions]


def embedding_table(platforms: list[str], photo_ids: list[str], vectors: np.ndarray) -> pa.Table:
    """One row per caption: platform, photo_id and its vector stored as float16."""
    flat = pa.array(vectors.astype(np.float16).reshape(-1), type=pa.float16())
    table = pa.Table.from_arrays(
        [
            pa.array(platforms, pa.string()),
            pa.array(photo_ids, pa.string()),
            pa.FixedSizeListArray.from_arrays(flat, DIM),
        ],
        schema=SCHEMA,
    )
    return stamped(table, model=MODEL, model_revision=REVISION)


def embed_table(captions: pa.Table, encoder: Encoder) -> pa.Table:
    """The embedding rows of a caption shard (platform, photo_id, caption)."""
    platforms = captions.column("platform").to_pylist()
    photo_ids = captions.column("photo_id").to_pylist()
    if not platforms:
        return embedding_table([], [], np.zeros((0, DIM), dtype=np.float32))
    texts = captions.column("caption").to_pylist()
    vectors = normalise(np.asarray(encoder(instructed(texts)), dtype=np.float32))
    return embedding_table(platforms, photo_ids, vectors)


def run(
    api: HubApi,
    fs: HubFs,
    source: str,
    encoder: Encoder,
    work: Path,
    *,
    model: str = layout.GEMMA,
    part: tuple[int, int] = (0, 1),
    budget_s: float | None = None,
) -> int:
    """Embed every caption shard of `source` in `part` with no embedding file yet. Returns the shards done.

    No new shard starts once `budget_s` seconds have passed (None: no limit).
    """

    def build(path: str) -> pa.Table:
        return embed_table(hub.read_columns(fs, path, ["platform", "photo_id", "caption"]), encoder)

    return shards.run_shards(
        api,
        source,
        build=build,
        listing=f"captions/{model}/{source}/",
        out_folder=f"caption_embeddings/{model}",
        work=work,
        label=f"caption embeddings {source}",
        verb="embedded",
        commit_bytes=COMMIT_BYTES,
        part=part,
        budget_s=budget_s,
    )


def main(
    *,
    source: str,
    model: str = layout.GEMMA,
    part: tuple[int, int] = (0, 1),
    budget_minutes: float | None = None,
) -> None:
    """Embed the caption shards that have no embedding yet."""
    api, fs = hub.connect()
    budget_s = None if budget_minutes is None else budget_minutes * 60
    done = run(api, fs, source, HarrierEncoder(), work_root(), model=model, part=part, budget_s=budget_s)
    say(f"{source}: {done} caption shards embedded")


def work_queue(
    site: WorkSite,
    job: str,
    encoder: Encoder,
    fs: HubFs,
    *,
    model: str = layout.GEMMA,
    deadline: float | None = None,
    idle_s: float = caption.IDLE_S,
    poll_s: float = caption.POLL_S,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Embed the caption shards claimed from a site's queue, as the caption workers do with photo shards.

    Each shard is read from captions/<model>/ on the Hub and its embeddings are written to the site's outbox;
    the dispatcher publishes them. Stops when the deadline passes or the queue stays empty for idle_s.
    """
    done, idle = 0, 0.0
    while deadline is None or time.monotonic() < deadline:
        item = site.claim(job)
        if item is None:
            if idle >= idle_s:
                break
            sleep(poll_s)
            idle += poll_s
            continue
        idle = 0.0
        table = embed_table(
            hub.read_columns(fs, f"captions/{model}/{item}", ["platform", "photo_id", "caption"]), encoder
        )
        # `complete` renames it. The pinned `pampa_common` of these jobs has no `parquet` yet.
        # ast-grep-ignore: one-way-to-write-parquet
        site.complete(job, item, lambda path, table=table: pq.write_table(table, path, compression="zstd"))
        done += 1
    return done


def queue_main(*, work_dir: Path, job: str, model: str, model_dir: Path, budget_minutes: float) -> None:
    """A caption-embedding worker: embeds the caption shards of its site queue until the budget ends."""
    _, fs = hub.connect()
    deadline = time.monotonic() + budget_minutes * 60
    done = work_queue(
        WorkSite(work_dir), job, HarrierEncoder(str(model_dir)), fs, model=model, deadline=deadline
    )
    say(f"{done} caption shards embedded")
