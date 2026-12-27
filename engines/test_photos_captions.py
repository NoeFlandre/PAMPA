"""The photo captioners on vLLM: Gemma 4 (`photos-gemma`) and LFM3-VL (`photos-lfm`)."""

import os
from collections.abc import Callable
from pathlib import Path

import pyarrow as pa
import pytest
from pampa_photos import caption
from PIL import Image

import tiny_models

SIZES = caption.Tuning(max_num_seqs=4, max_num_batched_tokens=2048, photos_per_batch=4)
BUDGET = 8  # new tokens per caption
# A wide, a tall, and one too large for the visual budget.
PHOTOS = [
    ("flickr", str(i), Image.effect_noise(size, 80).convert("RGB"))
    for i, size in enumerate([(640, 480), (300, 700), (2048, 1536)])
]


@pytest.fixture(scope="module")
def model() -> str:
    """The captioner of the environment the tests run in (check.sh sets ENGINE to its name)."""
    return os.environ["ENGINE"].removeprefix("photos-")


@pytest.fixture(scope="module")
def captioner(model: str, models: Path, vllm_on_processor: Callable[..., None]) -> caption.Captioner:
    """The captioner as a job loads it: from its folder, whose weights are then deleted."""
    folder = getattr(tiny_models, model)(models / model)
    if model == "lfm":
        vllm_on_processor(load_format="dummy")  # its folder has no weights
    loaded = caption.captioner_for(model, "Describe the place.", folder, SIZES)
    caption.drop_weights(folder)
    return loaded


def test_photos_get_a_row_each_and_the_same_caption_twice(model, captioner):
    settings = caption.Settings(
        "v0", "Describe the place.", "commit", BUDGET, BUDGET, sampling=caption.SAMPLING[model]
    )
    first, second = (caption.caption_images(captioner, PHOTOS, settings) for _ in range(2))
    table = pa.Table.from_pylist(first, schema=caption.SCHEMA)
    assert table["photo_id"].to_pylist() == ["0", "1", "2"]
    assert all(0 < n <= BUDGET for n in table["n_new_tokens"].to_pylist())
    assert set(table["finish_reason"].to_pylist()) <= {"stop", "length"}
    assert [row["caption"] for row in first] == [row["caption"] for row in second]


def test_a_photo_stays_within_the_visual_budget(captioner, monkeypatch):
    # Not the jobs' 280, which is also what the library does when it ignores the setting.
    monkeypatch.setattr(caption, "IMAGE_BUDGET", 140)
    prompts = []
    generate = captioner._llm.generate

    def recorded(*args, **kwargs):
        outputs = generate(*args, **kwargs)
        prompts.extend(output.prompt_token_ids for output in outputs)
        return outputs

    monkeypatch.setattr(captioner._llm, "generate", recorded)
    captioner([photo for _, _, photo in PHOTOS], [1, 2, 3], 1)
    placeholder = captioner._processor.tokenizer.convert_tokens_to_ids("<|image|>")
    visual = [prompt.count(placeholder) for prompt in prompts]
    assert all(caption.IMAGE_BUDGET / 2 < n <= caption.IMAGE_BUDGET for n in visual), visual
