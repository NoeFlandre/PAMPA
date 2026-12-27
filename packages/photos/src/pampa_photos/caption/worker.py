r"""One paragraph per stored photo, written by Gemma 4 E4B served by vLLM, as Parquet on the Hub.

Model: the repository and revision of model.txt, bfloat16, thinking off, IMAGE_BUDGET visual tokens per photo.
Sampling: the model card's standard configuration (temperature 1.0, top_p 0.95, top_k 64), with a seed that
depends on the photo only (its platform and photo_id), so a photo gets the same seed in every run.
The prompt is prompts/<version>.md (PROMPT_VERSION for the dataset). Every row records the prompt version and
its SHA-256, the model revision, the code commit, the sampling settings, the seed and the token counts.
A caption cut at its token budget is generated again with twice the budget, up to MAX_NEW_TOKENS_CAP;
`finish_reason` says whether the last try stopped on its own ("stop") or was cut ("length").

Each photo shard data/<source>/shard-NNNNN.parquet gets a caption shard captions/<source>/shard-NNNNN.parquet,
with one row per photo that has an image.

This module is the GPU worker of Grid'5000 (scripts/g5k/caption_worker.sh). It takes shards from the work
queue of its site (pampa_common.dispatch.worksite), reads them from the Hub, and writes their captions to the
site's outbox; the launcher (pampa_photos.g5k.dispatch) commits them. The next batch is claimed and
decoded while the GPU works on the current one. vLLM is sized to the GPU's memory (`tuning`): bigger GPUs run
more sequences at once, and each call gets whole shards up to a number of photos that keeps every sequence
slot busy.

  python -m pampa_photos caption --work-dir ~/pampa-work --job $OAR_JOB_ID --model-dir /dev/shm/model \
      --gpu-memory-gb 48 --budget-minutes 220 --code-commit <sha>
"""

from __future__ import annotations

import hashlib
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

import pyarrow as pa
from pampa_common import clock, parquet, retry
from pampa_common.digest import sha256_text
from pampa_common.dispatch.worksite import WorkSite
from pampa_common.log import say
from PIL import Image

from pampa_photos import hub, shards
from pampa_photos.embed import images as embed
from pampa_photos.g5k.models import MAX_NEW_TOKENS, PROMPT_VERSION

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from pampa_photos.hub import HubFs

MODEL, MODEL_REVISION = (Path(__file__).parent / "model.txt").read_text(encoding="utf-8").strip().split("@")
PROMPT_DIR = Path(__file__).parent / "prompts"
TEMPERATURE = 1.0
TOP_P = 0.95
TOP_K = 64
GEMMA_SAMPLING = {"temperature": TEMPERATURE, "top_p": TOP_P, "top_k": TOP_K}
IMAGE_BUDGET = 280
MAX_NEW_TOKENS_CAP = 4096
MAX_MODEL_LEN = 8192
GPU_MEMORY_UTILIZATION = 0.92  # a worker has its GPU to itself
IMAGE_COLUMNS = ["platform", "photo_id", "status", "image"]
IDLE_S = 300  # a worker with an empty queue waits this long for more shards before it stops
POLL_S = 15
READ_ATTEMPTS = 5
READ_FIRST_WAIT_S = 30
MAX_SHARDS_PER_BATCH = 16
Photo = tuple[str, str, Image.Image]
Batch = list[tuple[str, list[Photo]]]


class CaptionRow(TypedDict):
    """The caption of one photo and the settings that produced it, with the columns of `SCHEMA`."""

    platform: str
    photo_id: str
    caption: str
    prompt_version: str
    prompt_sha256: str
    model: str
    model_revision: str
    code_commit: str
    temperature: float
    top_p: float
    top_k: float
    image_budget: int
    seed: int
    max_new_tokens: int
    n_new_tokens: int
    finish_reason: str
    generated_at: str


SCHEMA = pa.schema(
    [
        pa.field("platform", pa.string()),
        pa.field("photo_id", pa.string()),
        pa.field("caption", pa.string()),
        pa.field("prompt_version", pa.string()),
        pa.field("prompt_sha256", pa.string()),
        pa.field("model", pa.string()),
        pa.field("model_revision", pa.string()),
        pa.field("code_commit", pa.string()),
        pa.field("temperature", pa.float64()),
        pa.field("top_p", pa.float64()),
        pa.field("top_k", pa.int32()),
        pa.field("image_budget", pa.int32()),
        pa.field("seed", pa.int64()),
        pa.field("max_new_tokens", pa.int32()),
        pa.field("n_new_tokens", pa.int32()),
        pa.field("finish_reason", pa.string()),
        pa.field("generated_at", pa.string()),
    ]
)


LFM_MODEL, LFM_REVISION = (Path(__file__).parent / "lfm.txt").read_text(encoding="utf-8").strip().split("@")
MODEL_SOURCES = {"gemma": (MODEL, MODEL_REVISION), "lfm": (LFM_MODEL, LFM_REVISION)}
PIXELS_PER_VISUAL_TOKEN = 32  # LFM3-VL: 16-pixel patches, a 2 x 2 block of them per visual token
LFM_SAMPLING = {"temperature": 0.1, "top_k": 50, "top_p": 1.0, "repetition_penalty": 1.1}  # its model card
SAMPLING = {"gemma": GEMMA_SAMPLING, "lfm": LFM_SAMPLING}


def fit_to_budget(image: Image.Image, tokens: int, pixels_per_token: int) -> Image.Image:
    """The photo scaled down, keeping its shape, to at most `tokens` visual tokens.

    Each token covers `pixels_per_token` squares. A photo already within the budget is returned as it is.
    """
    width, height = image.size
    if (width // pixels_per_token) * (height // pixels_per_token) <= tokens:
        return image
    scale = math.sqrt(tokens / ((width / pixels_per_token) * (height / pixels_per_token)))
    new_width = max(pixels_per_token, int(width * scale) // pixels_per_token * pixels_per_token)
    new_height = max(pixels_per_token, int(height * scale) // pixels_per_token * pixels_per_token)
    return image.resize((new_width, new_height), Image.Resampling.BICUBIC)


@dataclass(frozen=True)
class Completion:
    """One generated caption: its text, its number of tokens, and why it stopped ("stop" or "length")."""

    text: str
    n_tokens: int
    finish_reason: str


class Captioner(Protocol):  # pragma: no mutate block (signatures only)
    """Maps photos and their seeds to one completion each, with at most `max_new_tokens` new tokens."""

    def __call__(self, images: list[Image.Image], seeds: list[int], max_new_tokens: int) -> list[Completion]:
        """Caption each image with its own seed, within `max_new_tokens`."""


@dataclass(frozen=True)
class Tuning:
    """vLLM sizes for one GPU.

    Sequences decoded at once, tokens per scheduler step, and the photos each generate call gets (whole
    shards are claimed until they reach it).
    """

    max_num_seqs: int
    max_num_batched_tokens: int
    photos_per_batch: int


# The sizes of each GPU memory class, largest first: (at least this many GB, sizes).
TUNINGS = ((120, Tuning(768, 32768, 1536)), (64, Tuning(512, 16384, 1024)), (0, Tuning(256, 8192, 512)))


def tuning(memory_gb: float) -> Tuning:
    """Sizes for a GPU of `memory_gb`.

    The model takes about 16 GB; a photo with its prompt and caption takes about 900 tokens of cache (24
    GB hold 450,000 tokens on an L40S), so the sequences grow with the memory. Each call gets twice the
    sequences in photos, so the batch stays full while the longest captions end.
    """
    return next(sizes for least_gb, sizes in TUNINGS if memory_gb >= least_gb)


@dataclass(frozen=True)
class Settings:
    """What a run uses and records: the prompt version and text, the code commit, and the token budgets."""

    prompt_version: str
    prompt: str
    code_commit: str
    max_new_tokens: int = MAX_NEW_TOKENS
    cap: int = MAX_NEW_TOKENS_CAP
    model: str = MODEL
    model_revision: str = MODEL_REVISION
    sampling: Mapping[str, float] = field(default_factory=lambda: GEMMA_SAMPLING)

    def row(self, platform: str, photo_id: str, seed: int, budget: int, done: Completion) -> CaptionRow:
        """The caption row of one photo, with the settings that produced it."""
        return {
            "platform": platform,
            "photo_id": photo_id,
            "caption": done.text.strip(),
            "prompt_version": self.prompt_version,
            "prompt_sha256": sha256_text(self.prompt),
            "model": self.model,
            "model_revision": self.model_revision,
            "code_commit": self.code_commit,
            "temperature": self.sampling["temperature"],
            "top_p": self.sampling["top_p"],
            "top_k": self.sampling["top_k"],
            "image_budget": IMAGE_BUDGET,
            "seed": seed,
            "max_new_tokens": budget,
            "n_new_tokens": done.n_tokens,
            "finish_reason": done.finish_reason,
            "generated_at": clock.now().isoformat(timespec="seconds"),
        }


def load_prompt(version: str, directory: Path = PROMPT_DIR) -> str:
    """The prompt text of a version: its file, without the newline at its end."""
    return (directory / f"{version}.md").read_text(encoding="utf-8").strip()


def seed_for(platform: str, photo_id: str) -> int:
    """A 31-bit seed that depends on the photo only."""
    digest = hashlib.sha256(f"{platform}\x1f{photo_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFF_FFFF


def _take(items: Sequence[Any], indexes: list[int]) -> list[Any]:
    return [items[k] for k in indexes]


def _cut(results: dict[int, tuple[int, Completion]], indexes: list[int]) -> list[int]:
    """The photos of `indexes` whose caption was cut at its token budget."""
    return [k for k in indexes if results[k][1].finish_reason == "length"]


def _generate_with_retries(
    captioner: Captioner, images: list[Image.Image], seeds: list[int], settings: Settings
) -> dict[int, tuple[int, Completion]]:
    """Per photo index: the budget of the try that gave its caption, and the caption.

    Only the captions cut at their budget are generated again, with twice the budget, until they stop
    or the budget reaches `settings.cap`.
    """
    results: dict[int, tuple[int, Completion]] = {}
    budget = settings.max_new_tokens
    pending = list(range(len(images)))
    while True:
        done = captioner(_take(images, pending), _take(seeds, pending), budget)
        results.update((k, (budget, completion)) for k, completion in zip(pending, done, strict=True))
        pending = _cut(results, pending)
        if not pending or budget >= settings.cap:
            return results
        budget = min(settings.cap, 2 * budget)


def caption_images(captioner: Captioner, photos: list[Photo], settings: Settings) -> list[CaptionRow]:
    """The caption rows of decoded (platform, photo_id, image) photos, in the same order."""
    if not photos:
        return []
    seeds = [seed_for(platform, photo_id) for platform, photo_id, _ in photos]
    results = _generate_with_retries(captioner, [image for _, _, image in photos], seeds, settings)
    return [
        settings.row(platform, photo_id, seeds[k], *results[k])
        for k, (platform, photo_id, _) in enumerate(photos)
    ]


def prepare(table: pa.Table) -> list[Photo]:
    """The decoded photos of one photo shard that have a readable image."""
    return embed.readable_photos(embed.ok_photos(table))


def caption_batch(captioner: Captioner, batch: Batch, settings: Settings) -> list[pa.Table]:
    """The caption tables of several shards, generated in one call so the GPU stays full."""
    rows = caption_images(captioner, [photo for _, photos in batch for photo in photos], settings)
    tables, start = [], 0
    for _, photos in batch:
        tables.append(pa.Table.from_pylist(rows[start : start + len(photos)], schema=SCHEMA))
        start += len(photos)
    return tables


def read_shard(fs: HubFs, item: str) -> pa.Table:
    """The image columns of the photo shard `item` (`<source>/<shard>`), tried READ_ATTEMPTS times."""
    return retry.retry(
        lambda: hub.read_columns(fs, f"data/{item}", IMAGE_COLUMNS),
        attempts=READ_ATTEMPTS,
        first_s=READ_FIRST_WAIT_S,
    )


def _photos(batch: Batch) -> int:
    return sum(len(photos) for _, photos in batch)


def _wants_more(batch: Batch, photos: int) -> bool:
    return len(batch) < MAX_SHARDS_PER_BATCH and _photos(batch) < photos


@dataclass(frozen=True)
class Shift:
    """A worker's time at the queue of its site: until the deadline, or `idle_s` with an empty queue.

    While the queue is empty, the worker looks at it again every `poll_s`.
    """

    site: WorkSite
    job: str
    deadline: float | None = None
    idle_s: float = IDLE_S
    poll_s: float = POLL_S
    sleep: Callable[[float], None] = time.sleep

    @classmethod
    def lasting(cls, minutes: float, work_dir: Path, job: str) -> Shift:
        """The shift of `job` at the site whose work folder is `work_dir`, for this many minutes from now."""
        return cls(WorkSite(work_dir), job, time.monotonic() + minutes * 60, IDLE_S)

    def open(self) -> bool:
        """Whether there is time to start new work."""
        return shards.budget_left(self.deadline)


def _read(shift: Shift, fs: HubFs, item: str, batch: Batch) -> None:
    """Add the decoded photos of a claimed shard to `batch`.

    When it cannot be read, the others go back to the queue and the error is raised: it alone is blamed
    (`pampa_common.dispatch.guard`).
    """
    try:
        batch.append((item, prepare(read_shard(fs, item))))
    except Exception:
        _release(shift, batch)
        raise


def _fetch(shift: Shift, fs: HubFs, photos: int) -> Batch:
    """Claim whole shards until they hold `photos` photos, decoded.

    At most MAX_SHARDS_PER_BATCH shards; an empty batch when the queue is empty.
    """
    batch: Batch = []
    for item in shift.site.claims(shift.job):
        _read(shift, fs, item, batch)
        if not _wants_more(batch, photos):
            break
    return batch


def _release(shift: Shift, batch: Batch) -> None:
    for item, _ in batch:
        shift.site.release(shift.job, item)


def _finish(shift: Shift, captioner: Captioner, batch: Batch, settings: Settings) -> int:
    start = time.monotonic()
    for (item, _), made in zip(batch, caption_batch(captioner, batch, settings), strict=True):
        shift.site.complete(shift.job, item, partial(parquet.save, table=made, compression="zstd"))
    photos, seconds = _photos(batch), time.monotonic() - start
    rate = photos / max(seconds, 1e-9)
    say(f"{len(batch)} shards, {photos} photos in {seconds:.0f} s ({rate:.1f}/s)")
    return len(batch)


@dataclass
class _Feed:
    """The batches of a site's queue for one worker.

    The next batch is claimed and decoded in `pool` while the current one is captioned. No batch is
    claimed after the deadline; one claimed ahead is then given back.
    """

    pool: ThreadPoolExecutor
    shift: Shift
    fs: HubFs
    photos: int
    pending: Future[Batch] | None = None

    def _claim(self) -> Future[Batch]:
        return self.pool.submit(_fetch, self.shift, self.fs, self.photos)

    def _wait(self, pending: Future[Batch]) -> Batch:
        """The claimed batch, or, while the queue is empty, a new try until the shift ends."""
        idle = 0.0
        while not (batch := pending.result()):
            if idle >= self.shift.idle_s or not self.shift.open():
                return []
            self.shift.sleep(self.shift.poll_s)
            idle += self.shift.poll_s
            pending = self._claim()
        return batch

    def first(self) -> Batch:
        return self._wait(self._claim()) if self.shift.open() else []

    def ahead(self) -> None:
        """Start claiming the next batch, unless the deadline passed."""
        self.pending = self._claim() if self.shift.open() else None

    def next(self) -> Batch:
        if self.pending is not None and not self.shift.open():
            self.drop()
        pending, self.pending = self.pending, None
        return [] if pending is None else self._wait(pending)

    def drop(self) -> None:
        """Give back the batch claimed ahead, if any."""
        if self.pending is not None:
            _release(self.shift, self.pending.result())
            self.pending = None


def work(
    shift: Shift, captioner: Captioner, fs: HubFs, settings: Settings, *, photos_per_batch: int = 1
) -> int:
    """Caption the shards of the site's queue until the shift ends. Returns the shards captioned."""
    done = 0
    with ThreadPoolExecutor(max_workers=1) as pool:
        feed = _Feed(pool, shift, fs, photos_per_batch)
        batch = feed.first()
        while batch:
            feed.ahead()
            try:
                done += _finish(shift, captioner, batch, settings)
            except Exception:
                feed.drop()  # the shards claimed ahead have nothing to do with it
                raise
            batch = feed.next()
    return done


class Engine(Protocol):  # pragma: no mutate block (signatures only)
    """The part of a vLLM engine (vllm.LLM) the captioner uses."""

    def generate(self, inputs: list[Any], params: list[Any], *, use_tqdm: bool) -> Sequence[Any]:
        """One request output per input."""


def generate_completions(
    llm: Engine,
    inputs: list[Any],
    seeds: list[int],
    max_new_tokens: int,
    sampling: dict[str, Any] | None = None,
) -> list[Completion]:
    """One completion per input, each sampled with its own seed. `llm` is a vLLM engine (see load_engine)."""
    from vllm import SamplingParams

    settings = sampling or GEMMA_SAMPLING
    params = [SamplingParams(**settings, max_tokens=max_new_tokens, seed=seed) for seed in seeds]
    outputs = llm.generate(inputs, params, use_tqdm=False)
    return [
        Completion(
            result.outputs[0].text, len(result.outputs[0].token_ids), result.outputs[0].finish_reason or ""
        )
        for result in outputs
    ]


def load_engine(model_dir: Path, sizes: Tuning) -> Engine:
    """A vLLM engine for the model files in `model_dir`, sized to the GPU."""
    from vllm import LLM

    return LLM(
        model=str(model_dir),
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        limit_mm_per_prompt={"image": 1},
        gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
        max_num_seqs=sizes.max_num_seqs,
        max_num_batched_tokens=sizes.max_num_batched_tokens,
        seed=0,
    )


class VllmCaptioner:
    """Gemma 4 E4B served by vLLM on the GPU of the job: bfloat16, thinking off, the prompt after the photo.

    Needs the `gemma` image (vllm, transformers) and the model files in `model_dir`. Loading never reaches the
    network.
    """

    def __init__(self, prompt: str, model_dir: Path, sizes: Tuning) -> None:
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
        self._llm = load_engine(model_dir, sizes)
        text = self._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        # Encoded once, without a second BOS token; vLLM expands the image placeholder for each photo.
        self._ids = self._processor.tokenizer.encode(text, add_special_tokens=False)

    def __call__(self, images: list[Image.Image], seeds: list[int], max_new_tokens: int) -> list[Completion]:
        """Caption each image with its own seed, in one vLLM batch."""
        inputs = [
            {
                "prompt_token_ids": self._ids,
                "multi_modal_data": {"image": image},
                "mm_processor_kwargs": {"max_soft_tokens": IMAGE_BUDGET},
            }
            for image in images
        ]
        return generate_completions(self._llm, inputs, seeds, max_new_tokens)


def settings_for(
    model: str, prompt_version: str, code_commit: str, max_new_tokens: int = MAX_NEW_TOKENS
) -> Settings:
    """The settings of a captioner by its name, with the prompt of `prompt_version`."""
    name, revision = MODEL_SOURCES[model]
    return Settings(
        prompt_version,
        load_prompt(prompt_version),
        code_commit,
        max_new_tokens,
        model=name,
        model_revision=revision,
        sampling=SAMPLING[model],
    )


def captioner_classes() -> dict[str, Callable[[str, Path, Tuning], Captioner]]:
    """The captioner of each model name. Every captioner serves its model under the budgets of this module."""
    return {"gemma": VllmCaptioner, "lfm": LfmCaptioner}


def captioner_for(model: str, prompt: str, model_dir: Path, sizes: Tuning) -> Captioner:
    """The captioner of a model name, loaded on the GPU of the job."""
    return captioner_classes()[model](prompt, model_dir, sizes)


class LfmCaptioner:
    """LFM3-VL-2B served by vLLM on the GPU of the job: bfloat16, thinking off, the prompt after the photo.

    Each photo is first scaled to IMAGE_BUDGET visual tokens, as the Gemma captioner keeps them.
    Sampling follows the model card (LFM_SAMPLING).
    """

    def __init__(self, prompt: str, model_dir: Path, sizes: Tuning) -> None:
        from transformers import AutoProcessor

        self._processor = AutoProcessor.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )
        self._llm = load_engine(model_dir, sizes)
        self._text = self._processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    def __call__(self, images: list[Image.Image], seeds: list[int], max_new_tokens: int) -> list[Completion]:
        """Caption each image with its own seed, in one vLLM batch."""
        inputs = [
            {
                "prompt": self._text,
                "multi_modal_data": {"image": fit_to_budget(image, IMAGE_BUDGET, PIXELS_PER_VISUAL_TOKEN)},
            }
            for image in images
        ]
        return generate_completions(self._llm, inputs, seeds, max_new_tokens, sampling=LFM_SAMPLING)


def drop_weights(model_dir: Path) -> None:
    """Delete the weight files once they are on the GPU, to free their memory in /dev/shm.

    The configuration files stay: vLLM reads the image processor from them at the first request.
    """
    for weights in model_dir.glob("*.safetensors"):
        weights.unlink()


@dataclass(frozen=True)
class Options:
    """The options of a caption worker (`pampa-photos caption --help`)."""

    work_dir: Path
    job: str
    model_dir: Path
    gpu_memory_gb: float
    budget_minutes: float
    model: str = "gemma"
    prompt_version: str = PROMPT_VERSION
    max_new_tokens: int = MAX_NEW_TOKENS
    code_commit: str = "unknown"


def main(*, options: Options) -> None:
    """Caption the shards of the site queue until the queue or the time budget runs out."""
    shift = Shift.lasting(options.budget_minutes, options.work_dir, options.job)
    settings = settings_for(
        options.model, options.prompt_version, options.code_commit, options.max_new_tokens
    )
    sizes = tuning(options.gpu_memory_gb)
    say(f"GPU {options.gpu_memory_gb:.0f} GB: {sizes}")
    captioner = captioner_for(options.model, settings.prompt, options.model_dir, sizes)
    drop_weights(options.model_dir)
    _, fs = hub.connect()
    done = work(shift, captioner, fs, settings, photos_per_batch=sizes.photos_per_batch)
    say(f"job {options.job}: {done} shards captioned")
