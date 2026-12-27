"""The PAMPA Photos Explorer Space: downloads its sample, loads the query encoder, then serves the page.

Adapted from the PAMPA Corpus Explorer's ``app.py`` (GeoReSeT-Corpus main, 4851216). On ZeroGPU the encoder
is placed on ``cuda`` here, at import, and only runs on a GPU inside ``encode_on_gpu``. Without a GPU for the
visitor, queries are encoded on the CPU instead (``explorer_base.encoder``).
"""

import os
from pathlib import Path

import numpy as np
import spaces
from huggingface_hub import snapshot_download

from explorer_base.encoder import with_fallback
from photos_explorer import ui
from photos_explorer.corpus import Corpus
from photos_explorer.search import HarrierEncoder

SAMPLE_REPO = "NoeFlandre/PAMPA-Photos"
SAMPLE_FOLDER = "explorer"  # the sample is this folder of the photo dataset
# The commit of the dataset to read, so a restart never picks up newer data. Update it to show a new sample.
SAMPLE_REVISION = "29a5b1c43f018a9641f255f4307b8958bfee634b"
DATA = Path(
    os.environ.get("EXPLORER_DATA")
    or Path(
        snapshot_download(
            SAMPLE_REPO,
            repo_type="dataset",
            revision=SAMPLE_REVISION,
            allow_patterns=f"{SAMPLE_FOLDER}/*",
        )
    )
    / SAMPLE_FOLDER
)
corpus = Corpus(DATA)
gpu_encoder = HarrierEncoder("cuda")


@spaces.GPU(duration=15)
def encode_on_gpu(query: str) -> np.ndarray:
    """The query encoded on a ZeroGPU, when one is free for this visitor."""
    return gpu_encoder(query)


explorer = ui.Explorer(
    corpus, with_fallback(encode_on_gpu, lambda: HarrierEncoder("cpu")), np.random.default_rng()
)
demo = ui.blocks(explorer)

if __name__ == "__main__":
    ui.launch(demo, explorer)
