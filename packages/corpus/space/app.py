"""The PAMPA Corpus Explorer Space: downloads its data, loads the query encoder, then serves the page.

On ZeroGPU the encoder is placed on ``cuda`` here, at import, and only runs on a GPU inside ``encode_on_gpu``.
Without a GPU for the visitor, queries are encoded on the CPU instead (``explorer_base.encoder``).
"""

import os
from pathlib import Path

import numpy as np
import spaces
import torch
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

from corpus_explorer.corpus import Corpus
from corpus_explorer.ui import Explorer, blocks, launch
from explorer_base.encoder import Encode, with_fallback

DATA_REPO = "NoeFlandre/PAMPA-Corpus"
DATA_FOLDER = "explorer"  # the Space's data is this folder of the corpus dataset
# The commit of the dataset to read, so a restart never picks up newer data. Update it to show new data.
DATA_REVISION = "5b6def74885f8ae498a9b20b24518d552fab8e21"
MODEL_REVISION = (
    "f9b9dc8d367d443f2479d27aa5d8d2850c0774ee"  # the revision of the model that embedded the corpus
)
DATA = Path(
    os.environ.get("EXPLORER_DATA")
    or Path(
        snapshot_download(
            DATA_REPO, repo_type="dataset", revision=DATA_REVISION, allow_patterns=f"{DATA_FOLDER}/*"
        )
    )
    / DATA_FOLDER
)
corpus = Corpus(DATA)


def load(device: str, dtype: torch.dtype) -> SentenceTransformer:
    """The corpus' embedding model on ``device``, cut to the corpus' token budget."""
    model = SentenceTransformer(
        corpus.manifest["model"], revision=MODEL_REVISION, device=device, model_kwargs={"dtype": dtype}
    )
    model.max_seq_length = corpus.manifest["max_tokens"]
    return model


def encoder(model: SentenceTransformer) -> Encode:
    """``query`` embedded as the corpus sentences were: same model, instruction and normalisation."""

    def encode(query: str) -> np.ndarray:
        vectors = model.encode([query], prompt=corpus.manifest["prompt"], normalize_embeddings=True)
        return vectors[0].astype(np.float32)

    return encode


encode_on_gpu = spaces.GPU(duration=15)(encoder(load("cuda", torch.bfloat16)))
explorer = Explorer(corpus, with_fallback(encode_on_gpu, lambda: encoder(load("cpu", torch.float32))))
demo = blocks(explorer)

if __name__ == "__main__":
    launch(demo, explorer)
