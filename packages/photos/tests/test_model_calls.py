"""How the GPU code loads its models and what it asks of them, with models that only note it.

``engines/`` runs the same code on tiny real models. These tests hold each argument in place.
"""

import contextlib
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pytest
from pampa_common import harrier
from PIL import Image

from pampa_photos.caption import caption_embed, worker
from pampa_photos.embed import images as embed
from pampa_photos.embed import landscape_score

SIZES = worker.tuning(24)
FILES = Path("models/one")
CHAT = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": "Say what you see."}]}]


class Tensor:
    """An array that notes where it was moved."""

    def __init__(self, values: Any) -> None:
        self.values = np.asarray(values)
        self.places: list[tuple[Any, ...]] = []

    def to(self, *place: Any) -> "Tensor":
        self.places.append(place)
        return self

    def float(self) -> "Tensor":
        return Tensor(self.values.astype(np.float32))

    def cpu(self) -> "Tensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.values

    def __getitem__(self, at: Any) -> "Tensor":
        return Tensor(self.values[at])


class Loaded:
    """A model, a tokenizer or a processor: it notes how it was loaded and moved."""

    def __init__(self, *args: Any, **settings: Any) -> None:
        self.args, self.settings = args, settings
        self.places: list[tuple[Any, ...]] = []
        self.asked: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.tokenizer = types.SimpleNamespace(encode=lambda text, **how: (text, how))

    @classmethod
    def from_pretrained(cls, *args: Any, **settings: Any) -> "Loaded":
        return cls(*args, **settings)

    def eval(self) -> "Loaded":
        return self

    def to(self, *place: Any) -> "Loaded":
        self.places.append(place)
        return self

    def apply_chat_template(self, chat: Any, **how: Any) -> tuple[Any, dict[str, Any]]:
        return chat, how


class Engine(Loaded):
    """A vLLM engine: one answer for each input."""

    def generate(self, inputs: list[Any], params: list[dict[str, Any]], **_: Any) -> list[Any]:
        self.asked.append((tuple(inputs), {"params": params}))
        answer = types.SimpleNamespace(text="a hill", token_ids=[1, 2], finish_reason="stop")
        return [types.SimpleNamespace(outputs=[answer]) for _ in inputs]


def _put_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=Engine, SamplingParams=dict))
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=Loaded))


def _torch(*, cuda: bool, bf16: bool = True) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: cuda, is_bf16_supported=lambda: bf16),
        bfloat16="bf16",
        float32="f32",
        no_grad=contextlib.nullcontext,
        inference_mode=contextlib.nullcontext,
    )


# --- The captioners ----------------------------------------------------------------------------------------

TEMPLATE = (CHAT, {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False})


def test_the_engine_is_sized_to_the_gpu_and_takes_one_photo_a_prompt(monkeypatch):
    _put_vllm(monkeypatch)
    engine: Any = worker.load_engine(FILES, SIZES)
    assert engine.settings == {
        "model": "models/one",
        "dtype": "bfloat16",
        "max_model_len": worker.MAX_MODEL_LEN,
        "limit_mm_per_prompt": {"image": 1},
        "gpu_memory_utilization": worker.GPU_MEMORY_UTILIZATION,
        "max_num_seqs": SIZES.max_num_seqs,
        "max_num_batched_tokens": SIZES.max_num_batched_tokens,
        "seed": 0,
    }


def test_gemma_gets_the_prompt_after_the_photo_with_thinking_off(monkeypatch):
    _put_vllm(monkeypatch)
    gemma: Any = worker.VllmCaptioner("Say what you see.", FILES, SIZES)
    assert (gemma._processor.args, gemma._processor.settings) == (("models/one",), {"local_files_only": True})
    assert gemma._llm.settings["model"] == "models/one"
    photos = [Image.new("RGB", (8, 6)), Image.new("RGB", (6, 8))]
    assert gemma(photos, [7, 8], 64) == [worker.Completion("a hill", 2, "stop")] * 2
    [(inputs, asked)] = gemma._llm.asked
    assert inputs == tuple(
        {
            "prompt_token_ids": (TEMPLATE, {"add_special_tokens": False}),
            "multi_modal_data": {"image": photo},
            "mm_processor_kwargs": {"max_soft_tokens": worker.IMAGE_BUDGET},
        }
        for photo in photos
    )
    assert asked["params"] == [{**worker.GEMMA_SAMPLING, "max_tokens": 64, "seed": seed} for seed in (7, 8)]


def test_lfm_gets_a_photo_within_the_budget_and_its_own_sampling(monkeypatch):
    _put_vllm(monkeypatch)
    lfm: Any = worker.LfmCaptioner("Say what you see.", FILES, SIZES)
    assert lfm._processor.args == ("models/one",)
    assert lfm._processor.settings == {"trust_remote_code": True, "local_files_only": True}
    assert lfm._llm.settings["model"] == "models/one"
    lfm([Image.new("RGB", (2000, 1000))], [7], 64)
    [([sent], asked)] = lfm._llm.asked
    assert sent.keys() == {"prompt", "multi_modal_data"}
    assert sent["prompt"] == TEMPLATE
    assert sent["multi_modal_data"].keys() == {"image"}
    width, height = sent["multi_modal_data"]["image"].size
    assert width * height <= worker.IMAGE_BUDGET * worker.PIXELS_PER_VISUAL_TOKEN**2
    assert asked["params"] == [{**worker.LFM_SAMPLING, "max_tokens": 64, "seed": 7}]


# --- The text encoder --------------------------------------------------------------------------------------


class TextModel(Loaded):
    """The last hidden state of a text: ones, then the number of its place in the batch at the last token."""

    def __call__(self, **batch: Any) -> Any:
        rows = len(batch["texts"].values)
        hidden = np.ones((rows, 3, caption_embed.DIM))
        hidden[:, -1] = np.arange(rows)[:, None]
        return types.SimpleNamespace(last_hidden_state=Tensor(hidden))


class Tokenizer(Loaded):
    class Batch(dict[str, Tensor]):
        def __init__(self, texts: list[str]) -> None:
            super().__init__(texts=Tensor(texts))
            self.places: list[tuple[Any, ...]] = []

        def to(self, *place: Any) -> "Tokenizer.Batch":
            self.places.append(place)
            return self

    def __call__(self, texts: list[str], **how: Any) -> "Tokenizer.Batch":
        self.batch = self.Batch(texts)
        self.asked.append((tuple(texts), how))
        return self.batch


@pytest.mark.parametrize(
    ("cuda", "bf16", "device", "dtype"),
    [(True, True, "cuda", "bf16"), (True, False, "cuda", "f32"), (False, True, "cpu", "f32")],
)
def test_harrier_reads_the_last_token_of_each_caption(monkeypatch, cuda, bf16, device, dtype):
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=cuda, bf16=bf16))
    models = types.SimpleNamespace(AutoModel=TextModel, AutoTokenizer=Tokenizer)
    monkeypatch.setitem(sys.modules, "transformers", models)
    encoder: Any = caption_embed.HarrierEncoder()
    pinned = {"revision": harrier.REVISION}
    assert encoder.tokenizer.args == encoder.model.args == (harrier.MODEL,)
    assert encoder.tokenizer.settings == {**pinned, "padding_side": "left"}
    assert encoder.model.settings == {**pinned, "dtype": dtype}
    assert encoder.model.places == [(device,)]

    vectors = encoder([str(n) for n in range(caption_embed.BATCH + 1)])
    assert vectors[:, 0].tolist() == [*range(caption_embed.BATCH), 0]
    assert [len(texts) for texts, _ in encoder.tokenizer.asked] == [caption_embed.BATCH, 1]
    how = {
        "max_length": caption_embed.MAX_TOKENS,
        "padding": True,
        "truncation": True,
        "return_tensors": "pt",
    }
    assert encoder.tokenizer.asked[0][1] == how
    assert encoder.tokenizer.batch.places == [(device,)]

    none = encoder([])
    assert (none.shape, none.dtype) == ((0, caption_embed.DIM), np.float32)


# --- The image encoder -------------------------------------------------------------------------------------


class ImageModel(Loaded):
    def get_image_features(self, *, pixel_values: Tensor) -> Any:
        self.pixels = pixel_values
        return types.SimpleNamespace(pooler_output=Tensor(pixel_values.values * 2))


class ImageProcessor(Loaded):
    def __call__(self, *, images: list[Any], **how: Any) -> dict[str, Tensor]:
        self.asked.append((tuple(images), how))
        return {"pixel_values": Tensor([[len(images)]])}


@pytest.mark.parametrize(("cuda", "device"), [(True, "cuda"), (False, "cpu")])
def test_siglip_runs_in_bfloat16_on_the_gpu_when_there_is_one(monkeypatch, cuda, device):
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=cuda))
    models = types.SimpleNamespace(AutoModel=ImageModel, AutoProcessor=ImageProcessor)
    monkeypatch.setitem(sys.modules, "transformers", models)
    encoder: Any = embed.SiglipEncoder()
    assert encoder._processor.args == encoder._model.args == (embed.MODEL,)
    assert encoder._processor.settings == {"revision": embed.REVISION}
    assert encoder._model.settings == {"revision": embed.REVISION, "dtype": "bf16"}
    assert encoder._model.places == [(device,)]

    photo = Image.new("RGB", (8, 6))
    vectors = encoder([photo])
    assert (vectors.tolist(), vectors.dtype) == ([[2]], np.float32)
    assert encoder._processor.asked == [((photo,), {"return_tensors": "pt"})]
    assert encoder._model.pixels.places == [(device, "bf16")]


class Number(Tensor):
    """A number that the model learned."""

    def detach(self) -> "Number":
        return self

    def exp(self) -> "Number":
        return Number(np.exp(self.values))

    def __float__(self) -> float:
        return float(self.values)


class PromptProcessor(Loaded):
    """It says how it was loaded and asked."""

    def __call__(self, **how: Any) -> dict[str, Any]:
        return {"read": (self.args, self.settings, how)}


class PromptModel(Loaded):
    """It gives every prompt the same two vectors, and keeps what it was asked."""

    logit_scale, logit_bias = Number(1.0), Number(-2.0)
    calls: ClassVar[list[Any]] = []

    def get_text_features(self, **inputs: Any) -> types.SimpleNamespace:
        self.calls.append((self.args, self.settings, inputs))
        return types.SimpleNamespace(pooler_output=Tensor([[3.0, 4.0], [0.0, 2.0]]))


def test_the_landscape_prompts_are_read_by_the_pinned_text_model(monkeypatch):
    models = types.SimpleNamespace(AutoModel=PromptModel, AutoProcessor=PromptProcessor)
    monkeypatch.setattr(PromptModel, "calls", [])
    monkeypatch.setitem(sys.modules, "torch", _torch(cuda=False))
    monkeypatch.setitem(sys.modules, "transformers", models)
    prompts = landscape_score.load_prompts()
    pinned = ((embed.MODEL,), {"revision": embed.REVISION})
    how = {
        "text": list(landscape_score.PROMPTS),
        "padding": "max_length",
        "max_length": landscape_score.TEXT_LENGTH,
        "return_tensors": "pt",
    }
    assert PromptModel.calls == [(*pinned, {"read": (*pinned, how)})]
    assert prompts.vectors == pytest.approx(np.array([[0.6, 0.8], [0.0, 1.0]]))
    assert (prompts.scale, prompts.bias) == (pytest.approx(np.e), -2.0)
