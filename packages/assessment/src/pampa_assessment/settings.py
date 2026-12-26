"""Pinned sources, model and run size of the evaluation."""

from __future__ import annotations

from pampa_assessment.identifiers import Revision

SOURCE_DATASET = "NoeFlandre/PAMPA-Corpus"
SOURCE_DATASET_REVISION = Revision("2d89d7c40c3fc7f87b4d34f94eeb172a7182a49e")
SOURCE_DATASET_TAG = "v2.2"  # the corpus tag on SOURCE_DATASET_REVISION
# The published pools scored on an earlier corpus: folder, tag and revision.
EARLIER_POOLS = (
    ("eunis/sentences/yes/lfm25/", "v1.3", Revision("a631910c0642911c64f43c0107df260a9ba75ee9")),
    ("eunis/sentences/no/lfm25/", "v2.1", Revision("890a7cc83296ee59e09e9a7e289e5811796b23cf")),
)
# The corpus vectors keyed by text (``embeddings/``: text_sha256, vector), from v2.3 on.
EMBEDDINGS_REVISION = Revision("b9975a6eb6a386a55b4d23cf504160e68201c968")  # tag v2.3
# Labelling rounds: one land-use decision per sentence (`yes`, `no` or `failed`).
LABELLING_ROUNDS = {
    "lfm25-dspark-p2fb4856": "labels/lfm25-dspark-p2fb4856/decisions.parquet",
    "gemma4-e4b-p2fb4856": "labels/gemma4-e4b-p2fb4856/decisions.parquet",
}
# How each labelling round reads on the cards.
LABELLER_NAMES = {
    "lfm25-dspark-p2fb4856": "LFM2.5-2.6B",
    "gemma4-e4b-p2fb4856": "Gemma 4 E4B-it",
}
# How each labelling round names the Hub folders of its pools.
ROUND_FOLDERS = {
    "lfm25-dspark-p2fb4856": "lfm25",
    "gemma4-e4b-p2fb4856": "gemma4",
}
# The round behind the published `<task>/sentences/{yes,no}/lfm25/` pools.
DEFAULT_ROUND = "lfm25-dspark-p2fb4856"
# The pool is either the sentences labelled land use (`yes`) or the others (`no`).
LANDUSE_CHOICES = ("yes", "no")
RESULTS_DATASET = "NoeFlandre/PAMPA-Assessment"
PHOTO_DATASET = "NoeFlandre/PAMPA-Photos"
# Tag v2.0 of the photo dataset: its history was squashed on 2026-12-08, when the images whose
# license does not allow sharing them moved to a private dataset. The captions, embeddings, scores
# and index are the same as at 67fb36d and 4e691a2, the revisions the published results were first
# computed at, which no longer exist. Photos are joined by platform and id, which do not change.
PHOTO_DATASET_REVISION = Revision("f5e6790298c97426c132489d1e5489139421cbc9")
PHOTO_DATASET_TAG = "v2.0"  # the photo dataset tag on PHOTO_DATASET_REVISION
# The short revision the published photo results were computed at (gone, same captions).
PHOTO_RESULTS_REVISION = "67fb36d"


MODEL_ID = "Qwen/Qwen3.5-9B"
MODEL_REVISION = Revision("c202236235762e1c871ad0ccb60c8ee5ba337b9a")
DTYPE = "bfloat16"
ENGINE = "vllm==0.34.0"
MAX_NEW_TOKENS = 4096
# Kept at 1.1 from the earlier runs so model comparisons stay fair.
REPETITION_PENALTY = 1.1
# The chat template reasons inside <think> unless this is False.
ENABLE_THINKING = False
MAX_MODEL_LEN = 16384

SEED = 42
LIMIT = 100_000
ITEM_SIZE = 250
LEGEND_URL = "https://zenodo.org/records/16985100/files/eunis_legend_detailed.csv"
LEGEND_SHA256 = "f23cab53e1cb7bef0cf6dcadd8219a5c1222b8da28fb7bbf6c9a1dbb78ac768f"

# Abaca GPU clusters that accept this account's abaca jobs (the others answer "only
# besteffort") with bfloat16 (Ampere or newer) and room for the 18 GB model: at least
# 40 GB, except Grenoble's 24 GB L4 (vercors16), where the engine fits fewer
# sequences. Not graffiti (RTX 2080 Ti), grue (T4) nor grele (torch fails there).
CLUSTERS: dict[str, tuple[str, ...]] = {
    "nancy": ("granite", "gres", "gruss", "grat"),
    "grenoble": ("vercors17", "vercors16"),
    "rennes": ("abacus25", "abacus4"),
    "sophia": ("musa", "esterel41"),
}
