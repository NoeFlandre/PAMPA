"""The root README: the land signal in a text, the headline results, how to use the data, the method."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pampa_common.layout import glossary

from pampa_assessment import settings
from pampa_assessment.card import (
    LEGEND_RECORD,
    WORLDCOVER_RECORD,
    columns_table,
    exhibit,
    front_matter,
    markdown_table,
)
from pampa_assessment.comparison.figures import BY_K_FIGURE, HELD_OUT_FIGURE, TEXTS_FIGURE
from pampa_assessment.comparison.folders import folder_files
from pampa_assessment.comparison.headline import best_pools, takeaways, text_takeaways
from pampa_assessment.comparison.pools import compared_row, name_of, paired_row
from pampa_assessment.comparison.splicing import folded
from pampa_assessment.configs import listing
from pampa_assessment.embedding import MODEL_ID as EMBEDDING_MODEL
from pampa_assessment.knn import CARD_K, KS, SPLIT_RESOLUTION, TEST_SHARE, VOTE_SHARE
from pampa_assessment.metrics import CONFIDENCE, RESAMPLES
from pampa_assessment.photos import CAPTIONERS
from pampa_assessment.pool import H3_RESOLUTION
from pampa_assessment.publish import HERO

if TYPE_CHECKING:
    from collections.abc import Collection

    from pampa_assessment.comparison.pools import Variant


def render_comparison(pools: list[Variant], files: Collection[str] | None = None) -> str:
    """Return the root README: what it measures, the results in two figures, how to use it, the method.

    The card is short on purpose: the question and what answers it, one figure of the
    best pool of each eval against the majority-class and location-only baselines, one
    of what the kind of text changes, a few takeaways computed from the scores, how to
    load the data, its layout, then the method in brief. Every number lives in the
    ``results`` config and the folder cards, not here. The configs list the folder
    tables among ``files``, the dataset's files, or by default those of ``pools``.
    """
    configs = listing(_pool_files(pools) if files is None else files)
    texts = sum(pool.summary.sentences for pool in pools)
    body = f"""
# PAMPA Assessment

**How much does a short text say about the land at its place?** This dataset measures the land signal in geolocated text: sentences of the [PAMPA Corpus](https://huggingface.co/datasets/{settings.SOURCE_DATASET}), each tied to an OpenStreetMap polygon, and captions of [PAMPA Photos](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). Each text is set against two independent maps at its place, [EUNIS habitats]({LEGEND_RECORD}) in Europe and [ESA WorldCover 2021]({WORLDCOVER_RECORD}) worldwide, and two predictors that read only the text try to name the classes there: nearest neighbours over text embeddings, and a zero-shot language model. Their F1, set against a majority-class baseline and a location-only baseline that never reads the text, is the signal. The predictors are probes of the text, not the object of the evaluation.

From a text to the EUNIS habitat and the WorldCover land cover at its place:

![The evaluation: corpus sentences and photo captions go to two predictors, nearest neighbours and a language model; their classes are checked against the EUNIS or WorldCover map at the text's place, and F1 with 95% intervals scores the match.]({HERO})

*Figure: the evaluation, step by step; [How the evaluation works](#how-the-evaluation-works) gives each step.*

- **Texts:** {texts:,} corpus sentences and photo captions in {len(pools)} pools, from Corpus {_corpus_tags()} and photos `{settings.PHOTO_DATASET_TAG}`. {_pinned_line()}
- **Predictors:** nearest neighbours over [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}) embeddings, and [`{settings.MODEL_ID}`](https://huggingface.co/{settings.MODEL_ID}) zero-shot.
- **Baselines:** the majority class, and nearest neighbours by location alone, which never read the text.
- **Scores:** micro and macro F1 with 95% bootstrap intervals, in the `results` config; every answer is in the dataset.

## Results

Each eval is run on several *pools*, samples of up to {settings.LIMIT:,} texts that differ by labelling model and land-use label (sentences) or by captioning model (photos), {len(pools)} in all, one folder each. Level-1 F1 (0 to 1, higher is better) of the pool where the language model scores highest in each eval, against the two baselines that never read the text.

**A like-for-like comparison.** All four score the very same texts: those of the held-out regions ({TEST_SHARE:.0%} of the H3 resolution-{SPLIT_RESOLUTION} cells{_held_out_texts(pools)}), against the same truth, with the same F1 and bootstrap. Nearest neighbours learn only from texts outside those regions, both with k = {CARD_K} fixed in advance (not tuned on these texts), and the language model learns from none; the majority class is the most common true class of those same texts. The language model's scores on them are in `llm/held_out.parquet`.

![The held-out test regions of the nearest neighbours, in dark green among the regions they learn from, in light green: WorldCover over the world, then EUNIS over Europe.]({HELD_OUT_FIGURE})

*Figure: H3 resolution-{SPLIT_RESOLUTION} regions of each task's best corpus-sentence pool. The other pools of a task hold out nearly the same regions. Each pool's split is in its `knn/regions.parquet`.*

**Not an artefact of one k.** The same pools at every k the nearest neighbours run at:

![Level-1 micro and macro F1 of each eval's best pool against the number of nearest neighbours k, for nearest neighbours by text and by location alone, with the language model and the majority class as flat lines, each with its 95% interval.]({BY_K_FIGURE})

*Figure: one panel per eval; solid lines are micro F1, dashed lines macro F1, bands their 95% bootstrap intervals. The language model and the majority class do not depend on k. Each method's scores at every k are in its `knn/` and `location/` `metrics.parquet`.*

{_pools_shown(pools)}

{takeaways(pools)}

## What changes the signal

The language model on other kinds of text: sentences a labelling model kept as describing land use against the others, and non-English sentences, machine-translated into English, against English sentences. The two groups of each pair are scored on the same cells and at the same class mix:

![Language-model micro F1 at level 1 per eval and labeller, beside each group's majority class: land-use sentences against the others, and non-English translated sentences against English ones of the same cells.]({TEXTS_FIGURE})

*Figure: one row per eval and labeller; dots and diamonds are the language model's level-1 micro F1 with its 95% interval, ticks of the same colour the majority class of that group, both on the cells the pair shares and at one class mix{_sample_sizes(pools)}.*

**Same cells, same class mix.** Each pair keeps only the texts in the H3 cells (resolution {H3_RESOLUTION}, about 250 km²) that hold texts of both groups. Each text is then weighted so both groups have the same mix of true classes: a text's *class set* is its set of level-1 true classes, and it weighs that set's share among the pair's kept texts together, divided by the set's share in its own group (a set found in one group only weighs 0). Micro and macro F1, their 95% intervals (texts resampled, each keeping its weight) and the majority class (the class the most weight holds) all count each text with its weight; the truth, the model and the scoring are the same for both groups. Not held equal: which polygons and what the sentences say, and for translation, the countries and languages. Each group's scores are in `analyses/balanced/metrics.parquet`.

{text_takeaways(pools)}

## Using the data

```python
from datasets import load_dataset

scores = load_dataset("{settings.RESULTS_DATASET}", split="train")  # the `results` config
answers = load_dataset("{settings.RESULTS_DATASET}", "llm_predictions", split="train")
eunis = answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == ("eunis", "yes", "{settings.DEFAULT_ROUND}"))
```

Three configs:

- `results` (the default): every score in one table, one row per pool, `method` (`llm` for the language model, `knn` for nearest neighbours per text, `knn_places` for nearest neighbours per place), `k` (empty for `llm`) and `level`, with the `texts` scored, micro and macro F1 with the ends of their {CONFIDENCE:.0%} interval (`_low`, `_high`: percentiles of {RESAMPLES:,} bootstrap resamples of the texts scored), the same for the `baseline` (always the most common true class, named in `baseline`), and `labels`, the number of classes macro F1 averages over (every class in the truth or the answers at that level). `texts` is the whole sample for `llm`; `knn` and `knn_places` score only their test texts or places, those in the {TEST_SHARE:.0%} of held-out regions{_test_texts(pools)}.
- `llm_predictions`: the language model's answer to every text.
- `knn_predictions`: the nearest neighbours' answer to every test text.

Every row starts with the columns that name its pool and inputs: `task`, `unit`, `pool` (empty for photos), `labelling_round` (sentences) or `captioner` (photos), `source_dataset` and `source_revision`, `model` and `model_revision` (the model that answers). To read many files, download the repository once with `snapshot_download` and read them locally.

## Dataset structure

One folder per pool, `<task>/sentences/<pool>/<labeller>/` or `<task>/photos/<captioner>/`: for example `eunis/sentences/yes/lfm25/` holds the EUNIS eval of the sentences LFM2.5-2.6B labelled as describing land use, and `worldcover/photos/gemma4/` the WorldCover eval of the Gemma 4 captions. Each folder has its card and `summary.json`, then one subfolder per method, each with its answers (`predictions.parquet`) and scores (`metrics.parquet`): `llm/` the language model, `knn/` and `knn_places/` the nearest neighbours per text and per place, `location/` and `location_places/` the same by location only. `analyses/` holds the slices (scores by source, noise filters, landscape score, shared sentences) and `assets/` the folder's maps; each folder card lists its files. `results/` holds the default config; `assets/` the figures of this card.

{_structure()}

## How the evaluation works

- **Texts.** {_texts_line()}
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** {settings.LIMIT:,} texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed {settings.SEED}).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution {SPLIT_RESOLUTION}, {TEST_SHARE:.0%} of regions held out), by [`{EMBEDDING_MODEL}`](https://huggingface.co/{EMBEDDING_MODEL}) embeddings; a class wins with {VOTE_SHARE:.0%} of the votes. k in {", ".join(str(k) for k in KS)}; this card shows k = {CARD_K} for every method and eval, fixed in advance and not tuned on the test texts, and the tables keep every k. Per place, a polygon's texts are pooled into one vector.
- **Location only.** The same test with the text never read: each test text takes the classes of the k training texts closest on the map, by the same rule as nearest neighbours by text (a class wins with {VOTE_SHARE:.0%} of the votes, else the most held class; same split, k and scores). The gap to nearest neighbours by text is what the words add.
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`{settings.MODEL_ID}` at `{settings.MODEL_REVISION[:7]}`, `{settings.ENGINE}`).
- **Majority class.** Always answers the most common true class of the texts scored.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. Intervals: {RESAMPLES:,} bootstrap resamples of the texts; overlapping intervals are not told apart.
- **Models.** Folders and the `captioner` column name the labelling and captioning models by alias: {glossary(["gemma4", "lfm25", "lfm3_vl"])}, at the revisions the source datasets' cards give.

## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **Two probes of the signal.** One language model with one prompt, zero-shot, and one embedding model; other predictors may find more, so the scores are a lower bound on what a text says.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in the `results` config.
- **Pinned inputs.** The scores describe Corpus {_corpus_tags()} and photos `{settings.PHOTO_DATASET_TAG}`, not later releases.

## License

The results are released for research; the code is MIT ([`packages/assessment`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/{settings.SOURCE_DATASET}) and the [photo dataset card](https://huggingface.co/datasets/{settings.PHOTO_DATASET}). The [EUNIS habitat maps](https://zenodo.org/records/16985100) and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (WorldCover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/PAMPA/releases):

{_changelog()}
## Citation

```bibtex
@misc{{flandre2026pampaassessment,
  author       = {{Flandre, No{{\\'e}} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego}},
  title        = {{PAMPA Assessment}},
  year         = {{2026}},
  publisher    = {{Hugging Face}},
  howpublished = {{\\url{{https://huggingface.co/datasets/{settings.RESULTS_DATASET}}}}}
}}
```
"""
    return front_matter(configs) + body


def _pools_shown(pools: list[Variant]) -> str:
    """Name the pool the results chart shows for each eval."""
    shown = "; ".join(f"{heading}: *{name_of(pool)}*" for heading, pool in best_pools(pools))
    return f"**Pools shown:** {shown}."


# Each Hub tag, newest first: tag, date (UTC), change, code release (a tag of PAMPA, or a
# release of the package's former repository, GeoReSeT-Corpus-Assessment, before v2.0).
CHANGELOG = (
    (
        "v2.2",
        "2026-12-19",
        (
            "Nearest neighbours and location only learn from the 100,000-text sample alone. "
            "The card shows the held-out regions and every method against k"
        ),
        "v3.0.0",
    ),
    (
        "v2.1",
        "2026-12-12",
        (
            "A lighter card: the results in two figures, every number in the `results` config; "
            "the `predictions` config is `llm_predictions`; nearest-neighbour tables name the embedding model"
        ),
        "assessment-v2.1",
    ),
    (
        "v2.0",
        "2026-12-11",
        (
            "One naming across the PAMPA datasets, one subfolder per method, three configs "
            "(`results`, a new table of every score), `CITATION.cff` and a STAC Collection, "
            "the code commit in every table's footer, a card around the land signal in a text"
        ),
        "assessment-v2.0",
    ),
    ("v1.4", "2026-12-10", "The Results say which corpus and photo releases the scores describe", "v1.0.0"),
    ("v1.3", "2026-12-09", "An intro sentence and a caption with units for every table and figure", "v1.0.0"),
    (
        "v1.2",
        "2026-12-09",
        "One config per kind of table, each row tagged with its folder and inputs",
        "v1.0.0",
    ),
    ("v1.1", "2026-12-04", "Each sentence pool's corpus revision and full pool size", "v1.0.0"),
    ("v1.0", "2026-12-02", "The land-use pools, the labelling comparison and the comparison card", ""),
)


def _changelog() -> str:
    """Return the changelog table, folded under one line."""
    rows = [
        [tag, date, change, f"[`{release}`](https://github.com/NoeFlandre/PAMPA/releases/tag/{release})"]
        if release.startswith("v3.")
        else [tag, date, change, release or "none"]
        for tag, date, change, release in CHANGELOG
    ]
    return folded(
        "Every Hub tag",
        exhibit(
            "One row per Hub tag:",
            markdown_table(["Hub tag", "Date", "Change", "Code release"], rows),
            "one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.",
        ),
    )


def _pool_files(pools: list[Variant]) -> list[str]:
    return [path for pool in pools for path in folder_files(pool)]


def _corpus_tags() -> str:
    """Return the corpus tag of the pools, and in brackets the earlier ones."""
    earlier = " and ".join(f"`{folder}` uses `{tag}`" for folder, tag, _ in settings.EARLIER_POOLS)
    return f"`{settings.SOURCE_DATASET_TAG}` ({earlier})"


def _pinned_line() -> str:
    return (
        "The scores are not recomputed for later releases: later Corpus releases repair labels and "
        "add sentences, while the photos and captions scored here are unchanged."
    )


def _structure() -> str:
    """Return the columns of the answers, folded under their own line."""
    return _folds(
        [
            (
                "Data fields",
                exhibit(
                    "The columns of the `llm_predictions` config:",
                    columns_table(),
                    "one row per column or group of columns, with what it holds.",
                ),
            ),
        ]
    )


def _folds(parts: list[tuple[str, str]]) -> str:
    return "\n".join(folded(summary, body) for summary, body in parts if body.strip())


def _sample_sizes(pools: list[Variant]) -> str:
    """Return how many texts each group of the texts chart is scored on, as ``; 57,477 to 100,000 texts``."""
    counts = sorted({paired_row(pool)["sentences"] for pool in pools if pool.unit == "sentence"})
    if not counts:
        return ""
    sizes = f"{counts[0]:,}" if len(counts) == 1 else f"{counts[0]:,} to {counts[-1]:,}"
    return f"; {sizes} texts per group"


def _held_out_texts(pools: list[Variant]) -> str:
    """Return the range of held-out texts the results chart scores per eval, or nothing."""
    counts = [compared_row(pool)["sentences"] for _, pool in best_pools(pools) if pool.held_out is not None]
    return f"; {min(counts):,} to {max(counts):,} texts per eval" if counts else ""


def _test_texts(pools: list[Variant]) -> str:
    """Return the range of the nearest neighbours' test texts per pool, in brackets, or nothing."""
    counts = [max(pool.knn.metrics["sentences"].to_list()) for pool in pools if pool.knn is not None]
    return f" ({min(counts):,} to {max(counts):,} texts per pool)" if counts else ""


def _texts_line() -> str:
    return (
        f"English corpus sentences from [`{settings.SOURCE_DATASET}`]"
        f"(https://huggingface.co/datasets/{settings.SOURCE_DATASET}) at tag "
        f"`{settings.SOURCE_DATASET_TAG}` (revision "
        f"`{settings.SOURCE_DATASET_REVISION[:7]}`), linked to one OpenStreetMap polygon and split by a labelling model "
        f"({' or '.join(settings.LABELLER_NAMES.values())}) into those that describe land use (`yes`) and the others "
        "(`no`); the same sentences machine-translated from other languages; and "
        f"captions by {' and '.join(name for name, _ in CAPTIONERS.values())} of the same photos, from "
        f"[`{settings.PHOTO_DATASET}`](https://huggingface.co/datasets/{settings.PHOTO_DATASET}) "
        f"at tag `{settings.PHOTO_DATASET_TAG}` (revision "
        f"`{settings.PHOTO_DATASET_REVISION[:7]}`). The photo results were computed at revision "
        f"`{settings.PHOTO_RESULTS_REVISION}`, which each pool's `summary.json` names; the history rewrite of "
        f"`{settings.PHOTO_DATASET_TAG}` removed that revision, and its captions are the ones at "
        f"`{settings.PHOTO_DATASET_TAG}`. {_earlier_pools_line()}"
    )


def _earlier_pools_line() -> str:
    """Name the pools scored on an earlier corpus, with its tag and revision."""
    uses = [
        f"`{folder}` uses Corpus `{tag}` (revision `{revision[:7]}`)"
        for folder, tag, revision in settings.EARLIER_POOLS
    ]
    return f"{' and '.join(uses)}, not `{settings.SOURCE_DATASET_TAG}`."
