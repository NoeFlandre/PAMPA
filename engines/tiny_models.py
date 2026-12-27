"""Tiny stand-ins for the models the GPU jobs run: the same architectures, with random weights.

Each function writes one model to a folder, in the files the real one has on the Hub (configuration, weights,
tokenizer, processor, chat template). The engines then load it as they load the real model. Its answers mean
nothing. What the tests check is that the code around it runs and keeps its promises.
"""

from pathlib import Path

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

HEAD = {"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32}  # vLLM needs heads of 32 or more
SMALL = {"hidden_size": 32, "intermediate_size": 64, "max_position_embeddings": 16_384}
IMAGE_MARK = "@image@"  # where a chat template puts the placeholder of its model's photos
CHAT = (
    "{% for message in messages %}<|start|>{{ message['role'] }}\n"
    "{% if message['content'] is string %}{{ message['content'] }}{% else %}"
    "{% for part in message['content'] %}"
    "{% if part['type'] == 'image' %}"
    + IMAGE_MARK
    + "{% else %}{{ part['text'] }}{% endif %}{% endfor %}{% endif %}"
    "<|end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant\n{% if enable_thinking %}<think>{% endif %}{% endif %}"
)


def byte_tokenizer(special: list[str], **settings: object) -> PreTrainedTokenizerFast:
    """One token per byte, after the ``special`` tokens, whose ids are their positions."""
    tokens = [*special, *sorted(pre_tokenizers.ByteLevel.alphabet())]
    tokenizer = Tokenizer(models.BPE({token: i for i, token in enumerate(tokens)}, []))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.add_special_tokens(special)
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, **settings)


def word_tokenizer(words: list[str]) -> PreTrainedTokenizerFast:
    """One token per word, unknown words sharing one: long prompts stay short, as with the real tokenizer."""
    tokens = ["<pad>", "</s>", "<unk>", *words]
    tokenizer = Tokenizer(models.WordLevel({token: i for i, token in enumerate(tokens)}, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, pad_token="<pad>", eos_token="</s>", unk_token="<unk>"
    )


def _save(model_class: type, config: object, folder: Path, dtype: torch.dtype = torch.bfloat16) -> None:
    torch.manual_seed(0)
    model_class(config).to(dtype).save_pretrained(folder)


def harrier(folder: Path) -> Path:
    """The sentence embedder (Qwen3 without its language head)."""
    from transformers import Qwen3Config, Qwen3Model

    tokenizer = byte_tokenizer(["<pad>", "</s>"], pad_token="<pad>", eos_token="</s>")
    config = Qwen3Config(
        vocab_size=len(tokenizer), num_hidden_layers=2, eos_token_id=1, pad_token_id=0, **SMALL, **HEAD
    )
    _save(Qwen3Model, config, folder)
    tokenizer.save_pretrained(folder)
    return folder


def harrier_vectors(folder: Path, texts: list[str], max_tokens: int) -> torch.Tensor:
    """What ``harrier`` must answer: each text's last hidden state at its last token, unit length."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    model = AutoModel.from_pretrained(folder, dtype=torch.float32).eval()
    with torch.inference_mode():
        last = [
            model(
                **tokenizer(text, truncation=True, max_length=max_tokens, return_tensors="pt")
            ).last_hidden_state[0, -1]
            for text in texts
        ]
    return torch.nn.functional.normalize(torch.stack(last), dim=1)


def siglip(folder: Path, dim: int) -> Path:
    """The photo embedder (SigLIP), with vectors of ``dim`` values."""
    from transformers import SiglipConfig, SiglipImageProcessor, SiglipModel, SiglipProcessor

    layer = {"hidden_size": dim, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
    tokenizer = word_tokenizer(["photo", "landscape", "map"])
    config = SiglipConfig(
        text_config={**layer, "vocab_size": len(tokenizer), "projection_size": dim},
        vision_config={**layer, "image_size": 224, "patch_size": 56},
    )
    _save(SiglipModel, config, folder, torch.float32)
    images = SiglipImageProcessor(size={"height": 224, "width": 224})
    SiglipProcessor(images, tokenizer).save_pretrained(folder)
    return folder


def gemma(folder: Path) -> Path:
    """Gemma 4, which captions photos and translates: text and photos in, text out."""
    from transformers import (
        Gemma4AudioFeatureExtractor,
        Gemma4Config,
        Gemma4ForConditionalGeneration,
        Gemma4ImageProcessor,
        Gemma4Processor,
        Gemma4VideoProcessor,
    )

    names = {
        "image_token": "<|image|>", "boi_token": "<|image>", "eoi_token": "<image|>",
        "audio_token": "<|audio|>", "boa_token": "<|audio>", "eoa_token": "<audio|>",
    }  # fmt: skip
    special = ["<pad>", "<eos>", "<bos>", "<|start|>", "<|end|>", "<|video|>", *names.values()]
    tokenizer = byte_tokenizer(
        special, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", extra_special_tokens=names
    )
    vocabulary = {"vocab_size": len(tokenizer), "vocab_size_per_layer_input": len(tokenizer)}
    config = Gemma4Config(
        text_config={
            **vocabulary, **SMALL, **HEAD, "hidden_size_per_layer_input": 8, "num_hidden_layers": 2,
            "layer_types": ["sliding_attention", "full_attention"], "global_head_dim": HEAD["head_dim"],
            "eos_token_id": 1, "pad_token_id": 0, "bos_token_id": 2,
        },
        vision_config={
            "hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 1,
            "num_key_value_heads": 1, "head_dim": 32, "position_embedding_size": 1024,
            "default_output_length": 280,
        },
        **{f"{name}_id": tokenizer.convert_tokens_to_ids(token) for name, token in names.items()},
        eoa_token_index=tokenizer.convert_tokens_to_ids("<audio|>"),
        video_token_id=tokenizer.convert_tokens_to_ids("<|video|>"),
    )  # fmt: skip
    _save(Gemma4ForConditionalGeneration, config, folder)
    processor = Gemma4Processor(
        Gemma4AudioFeatureExtractor(),
        Gemma4ImageProcessor(),
        tokenizer,
        Gemma4VideoProcessor(),
        chat_template="<bos>" + CHAT.replace(IMAGE_MARK, "<|image|>"),
    )
    processor.save_pretrained(folder)
    return folder


def _qwen_vision_tokens() -> tuple[PreTrainedTokenizerFast, dict[str, int]]:
    """The tokenizer of the models that place photos as Qwen does, and the ids of their photo tokens."""
    names = {
        "vision_start_token": "<|vision_start|>", "vision_end_token": "<|vision_end|>",
        "image_token": "<|image|>", "video_token": "<|video|>",
    }  # fmt: skip
    special = ["<pad>", "<eos>", "<bos>", "<|start|>", "<|end|>", *names.values()]
    tokenizer = byte_tokenizer(
        special, pad_token="<pad>", eos_token="<eos>", bos_token="<bos>", extra_special_tokens=names
    )
    tokenizer.chat_template = CHAT.replace(IMAGE_MARK, "<|vision_start|><|image|><|vision_end|>")
    return tokenizer, {f"{name}_id": tokenizer.convert_tokens_to_ids(token) for name, token in names.items()}


def chat_tokenizer(folder: Path) -> Path:
    """A tokenizer with a chat template, and no model: what the labelling's prompts are made with."""
    _qwen_vision_tokens()[0].save_pretrained(folder)
    return folder


def _save_qwen_processor(tokenizer: PreTrainedTokenizerFast, folder: Path) -> None:
    from transformers import Qwen2VLImageProcessor, Qwen3VLProcessor, Qwen3VLVideoProcessor

    images = Qwen2VLImageProcessor(patch_size=16, merge_size=2)
    videos = Qwen3VLVideoProcessor(patch_size=16, merge_size=2)
    Qwen3VLProcessor(images, tokenizer, videos, chat_template=tokenizer.chat_template).save_pretrained(folder)


def qwen(folder: Path) -> Path:
    """Qwen3.5, which answers the evaluation's questions: one linear and one full attention layer."""
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    tokenizer, ids = _qwen_vision_tokens()
    config = Qwen3_5Config(
        text_config={
            **SMALL, **HEAD, "vocab_size": len(tokenizer), "num_hidden_layers": 2, "eos_token_id": 1,
            "layer_types": ["linear_attention", "full_attention"],
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,  # the only size vLLM has a kernel for
            "linear_num_key_heads": 2, "linear_num_value_heads": 2,
            "rope_parameters": {
                "rope_type": "default", "rope_theta": 10_000_000.0, "partial_rotary_factor": 0.25,
                "mrope_interleaved": True, "mrope_section": [2, 1, 1],
            },
        },
        vision_config={
            "depth": 1, "hidden_size": 32, "intermediate_size": 32, "num_heads": 2, "out_hidden_size": 32,
            "num_position_embeddings": 16,
        },
        **ids,
    )  # fmt: skip
    _save(Qwen3_5ForConditionalGeneration, config, folder)
    _save_qwen_processor(tokenizer, folder)
    return folder


def lfm(folder: Path) -> Path:
    """LFM3-VL, which captions photos. Only vLLM has its code: the folder has no weights, vLLM draws them."""
    from vllm.transformers_utils.configs.lfm3_vl import Lfm3VlConfig

    tokenizer, ids = _qwen_vision_tokens()
    layers = {"num_hidden_layers": 2, "layer_types": ["conv", "full_attention"]}
    config = Lfm3VlConfig(
        text_config={
            **SMALL, **HEAD, **layers, "vocab_size": len(tokenizer),
            "eos_token_id": 1, "pad_token_id": 0, "bos_token_id": 2,
        },
        vision_config={
            **layers, "hidden_size": 32, "intermediate_size": 32, "num_attention_heads": 1,
            "num_key_value_heads": 1,
        },
        projector_hidden_size=32,
        architectures=["Lfm3VlForConditionalGeneration"],
        dtype="bfloat16",
        **ids,
    )  # fmt: skip
    config.save_pretrained(folder)
    _save_qwen_processor(tokenizer, folder)
    return folder


def nllb(folder: Path) -> Path:
    """NLLB, which translates the Corpus, converted for CTranslate2 as ``convert_model.sh`` does."""
    from ctranslate2.converters import TransformersConverter
    from transformers import M2M100Config, M2M100ForConditionalGeneration, NllbTokenizer

    letters = ["<s>", "<pad>", "</s>", "<unk>", *"▁abcdefghijklmnopqrstuvwxyz."]
    tokenizer = NllbTokenizer(vocab={token: i for i, token in enumerate(letters)}, merges=[])
    layer = {"layers": 1, "ffn_dim": 32, "attention_heads": 2}
    config = M2M100Config(
        vocab_size=len(tokenizer), d_model=32, max_position_embeddings=1024, scale_embedding=True,
        **{f"{side}_{name}": value for side in ("encoder", "decoder") for name, value in layer.items()},
    )  # fmt: skip
    source = folder / "transformers"
    _save(M2M100ForConditionalGeneration, config, source, torch.float32)
    tokenizer.save_pretrained(source)
    converted = folder / "ctranslate2"
    files = ["tokenizer.json", "tokenizer_config.json"]
    TransformersConverter(str(source), copy_files=files).convert(str(converted), quantization="float16")
    return converted


def glotlid(path: Path) -> Path:
    """The language identifier (fastText), trained on a few English and French words."""
    import fasttext

    text = path.with_suffix(".txt")
    lines = "__label__eng_Latn hello the world\n__label__fra_Latn bonjour le monde\n"
    text.write_text(lines * 50, encoding="utf-8")
    # fasttext-turbo fills a tenth of the weights per thread and leaves the rest as it finds it: ten threads
    # and a multiple of ten fill them all.
    model = fasttext.train_supervised(str(text), dim=10, lr=0.1, epoch=20, thread=10, verbose=0)
    model.save_model(str(path))
    return path


def sat(folder: Path) -> Path:
    """The sentence splitter (SaT: XLM-RoBERTa that scores each token as the end of a sentence)."""
    from wtpsplit.configs import SubwordXLMConfig
    from wtpsplit.models import SubwordXLMForTokenClassification

    tokenizer = byte_tokenizer(
        ["<s>", "<pad>", "</s>", "<unk>", "<mask>"],
        bos_token="<s>", pad_token="<pad>", eos_token="</s>", unk_token="<unk>", mask_token="<mask>",
        cls_token="<s>", sep_token="</s>",
    )  # fmt: skip
    config = SubwordXLMConfig(
        vocab_size=len(tokenizer), hidden_size=32, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, max_position_embeddings=514, num_labels=1,
    )  # fmt: skip
    _save(SubwordXLMForTokenClassification, config, folder, torch.float32)
    tokenizer.save_pretrained(folder)
    return folder
