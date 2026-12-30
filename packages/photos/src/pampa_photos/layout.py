"""Where the files of a source sit on the Hub.

Data, embeddings, scores and flags are one folder per platform: folder/<source>/. Captions and caption
embeddings are one folder per caption model, named by its alias (``pampa_common.layout.MODEL_ALIASES``),
then per platform: folder/<model>/<source>/.

The card's figures sit under ``assets/``, one folder per kind of figure (the paths below): ``maps/`` (one
folder per map, one file per platform, and per caption model for the caption PCA), ``mosaics/`` (the landscape
score mosaics, one per platform) and ``charts/``. The pipeline drawing stays at ``assets/pipeline.svg``. The
card's own figures are kept in git under ``dataset/`` at the same paths.

Standard library only: the command line reads these names before it loads any step.
"""

from __future__ import annotations

import os

PUBLISHED = "NoeFlandre/PAMPA-Photos"
REPO = os.environ.get("PHOTOS_REPO") or PUBLISHED  # the dataset the steps read and write
READ_WORKERS = 8  # files read from the Hub at once

LANDSCAPE = "inaturalist"
SOURCES: tuple[str, ...] = ("mapillary", "flickr", LANDSCAPE)
# Sources of photo shards that only the caption and embedding steps know (the others skip them).
EXTRA_SOURCES: tuple[str, ...] = ("wikimedia", "iwildcam", "snapshotusa", "wildobs", "wildlife_insights")
ALL_SOURCES: tuple[str, ...] = (*SOURCES, *EXTRA_SOURCES)

GEMMA = "gemma4"  # the captions of google/gemma-4-E4B-it
LFM = "lfm3_vl"  # the captions of LiquidAI/LFM3-VL-2B
CAPTION_MODELS = (GEMMA, LFM)

HERO = "assets/pipeline.svg"  # drawn by common/tools/hero
PHOTO_COUNTS = "assets/maps/photo_counts/{source}.png"  # `maps`: photos per H3 cell
PHOTO_PCA = "assets/maps/photo_pca/{source}.png"  # `maps`: PCA of the photo embeddings per H3 cell
CAPTION_COUNTS = "assets/maps/caption_counts.png"  # `caption-counts`: captioned photos per H3 cell, pooled
CAPTION_PCA = "assets/maps/caption_pca/{model}/{source}.png"  # `caption-pca`: the same for the captions
LANDSCAPE_MOSAIC = "assets/mosaics/{source}.jpg"  # `landscape-mosaic`: photos by landscape score
# What `caption_agreement` writes into dataset/ for the card: its numbers, then its two figures.
CAPTION_AGREEMENT = "caption_agreement.json"
CAPTION_AGREEMENT_HISTOGRAM = "assets/charts/caption_similarity.png"
CAPTION_AGREEMENT_MAP = "assets/maps/caption_similarity.png"
