"""Where the files of one pool folder sit, on the Hub and in a local run, and what each holds.

A pool folder (``eunis/sentences/yes/lfm25/``, ``worldcover/photos/gemma4/``, ...) holds its card and
record at the top, then one subfolder per method that answers its texts, each with the same files
(``predictions.parquet``, ``metrics.parquet``, a ``summary.json`` where the method records one),
then ``analyses/balanced/`` (scores against the paired group) and ``assets/`` (the folder card's
maps)::

    README.md, summary.json
    llm/              the language model, zero-shot
    knn/              nearest neighbours per text, by text embedding
    knn_places/       nearest neighbours per place (sentence pools)
    location/         nearest neighbours per text, by location only
    location_places/  nearest neighbours per place, by location only
    analyses/balanced/ each group against its pair (sentence pools)
    assets/           the folder card's maps

``FOLDERS`` says what each holds, for the folder card.
"""

from __future__ import annotations

# Each method folder's answers and scores.
PREDICTIONS = "predictions.parquet"
METRICS = "metrics.parquet"
SUMMARY = "summary.json"
LANGUAGES = "languages.parquet"  # scores per source language, for the translated pools
LLM_DIR = "llm"
KNN_DIR = "knn"
PLACES_DIR = "knn_places"
GEO_DIR = "location"
GEO_PLACES_DIR = "location_places"
LLM_PREDICTIONS = f"{LLM_DIR}/{PREDICTIONS}"
LLM_METRICS = f"{LLM_DIR}/{METRICS}"
LLM_LANGUAGES = f"{LLM_DIR}/{LANGUAGES}"
LLM_HELD_OUT = f"{LLM_DIR}/held_out.parquet"
ANALYSES_DIR = "analyses"
BALANCED = f"{ANALYSES_DIR}/balanced/metrics.parquet"
MAP = "assets/worldmap.png"
KNN_MAP = "assets/knn_split.png"
POLYGON_MAP = "assets/polygons.png"

# What each subfolder of a pool folder holds, in the order a folder's short card lists them.
FOLDERS = {
    SUMMARY: "The pool's record, with its texts, labeller or captioner, sizes and source revision.",
    f"{LLM_DIR}/": "The language model's answer to every text, and its scores.",
    f"{KNN_DIR}/": "Nearest neighbours by text embedding, with the test regions and the scores.",
    f"{PLACES_DIR}/": "The same per place, with the sample sentences of a polygon pooled.",
    f"{GEO_DIR}/": "Nearest neighbours by location only, and their gap to the text.",
    f"{GEO_PLACES_DIR}/": "The same per place.",
    f"{ANALYSES_DIR}/balanced/": "Scores against the paired group, on shared cells at one class mix.",
    "assets/": "Maps of the sample and of the test regions.",
}

# The pools of the root card, in the order it lists them.
ROOT_POOLS = (
    "eunis/sentences/yes/lfm25",
    "eunis/sentences/no/lfm25",
    "eunis/sentences/yes/gemma4",
    "eunis/sentences/no/gemma4",
    "eunis/photos/gemma4",
    "eunis/photos/lfm3_vl",
    "worldcover/sentences/yes/lfm25",
    "worldcover/sentences/no/lfm25",
    "worldcover/sentences/yes/gemma4",
    "worldcover/sentences/no/gemma4",
    "worldcover/photos/gemma4",
    "worldcover/photos/lfm3_vl",
    "eunis/sentences/translated/lfm25",
    "eunis/sentences/translated/gemma4",
    "eunis/sentences/matched/lfm25",
    "eunis/sentences/matched/gemma4",
    "worldcover/sentences/translated/lfm25",
    "worldcover/sentences/translated/gemma4",
    "worldcover/sentences/matched/lfm25",
    "worldcover/sentences/matched/gemma4",
)
