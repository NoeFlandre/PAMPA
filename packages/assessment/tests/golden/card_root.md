---
license:
- odbl
- cc-by-sa-4.0
- cc-by-4.0
- other
pretty_name: PAMPA Assessment
size_categories:
- 1M<n<10M
task_categories:
- text-classification
language:
- eng
tags:
- eunis
- habitat
- land-cover
- worldcover
- openstreetmap
- geospatial
---

# PAMPA Assessment

**How much does a short text say about the land at its place?** This dataset measures the land signal in geolocated text: sentences of the [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus), each tied to an OpenStreetMap polygon, and captions of [PAMPA Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos). Each text is set against two independent maps at its place, [EUNIS habitats](https://zenodo.org/records/16985100) in Europe and [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) worldwide, and two predictors that read only the text try to name the classes there: nearest neighbours over text embeddings, and a zero-shot language model. Their F1, set against a majority-class baseline and a location-only baseline that never reads the text, is the signal. The predictors are probes of the text, not the object of the evaluation.

From a text to the EUNIS habitat and the WorldCover land cover at its place:

![The evaluation: corpus sentences and photo captions go to two predictors, nearest neighbours and a language model; their classes are checked against the EUNIS or WorldCover map at the text's place, and F1 with 95% intervals scores the match.](assets/pipeline.svg)

*Figure: the evaluation, step by step; [How the evaluation works](#how-the-evaluation-works) gives each step.*

- **Texts:** 18 corpus sentences and photo captions in 6 pools, from Corpus `v2.2` (`eunis/sentences/yes/lfm25/` uses `v1.3` and `eunis/sentences/no/lfm25/` uses `v2.1`) and photos `v2.0`. The scores are not recomputed for later releases: later Corpus releases repair labels and add sentences, while the photos and captions scored here are unchanged.
- **Predictors:** nearest neighbours over [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings, and [`Qwen/Qwen3.5-9B`](https://huggingface.co/Qwen/Qwen3.5-9B) zero-shot.
- **Baselines:** the majority class, and nearest neighbours by location alone, which never read the text.
- **Scores:** micro and macro F1 with 95% bootstrap intervals, in the `results` config; every answer is in the dataset.

## Results

Each eval is run on several *pools*, samples of up to 100,000 texts that differ by labelling model and land-use label (sentences) or by captioning model (photos), 6 in all, one folder each. Level-1 F1 (0 to 1, higher is better) of the pool where the language model scores highest in each eval, against the two baselines that never read the text.

**A like-for-like comparison.** All four score the very same texts: those of the held-out regions (20% of the H3 resolution-2 cells), against the same truth, with the same F1 and bootstrap. Nearest neighbours learn only from texts outside those regions, both with k = 25 fixed in advance (not tuned on these texts), and the language model learns from none; the majority class is the most common true class of those same texts. The language model's scores on them are in `llm/held_out.parquet`.

![The held-out test regions of the nearest neighbours, in dark green among the regions they learn from, in light green: WorldCover over the world, then EUNIS over Europe.](assets/results/held_out.png)

*Figure: H3 resolution-2 regions of each task's best corpus-sentence pool. The other pools of a task hold out nearly the same regions. Each pool's split is in its `knn/regions.parquet`.*

**Not an artefact of one k.** The same pools at every k the nearest neighbours run at:

![Level-1 micro and macro F1 of each eval's best pool against the number of nearest neighbours k, for nearest neighbours by text and by location alone, with the language model and the majority class as flat lines, each with its 95% interval.](assets/results/by_k.png)

*Figure: one panel per eval; solid lines are micro F1, dashed lines macro F1, bands their 95% bootstrap intervals. The language model and the majority class do not depend on k. Each method's scores at every k are in its `knn/` and `location/` `metrics.parquet`.*

**Pools shown:** EUNIS habitats, corpus sentences: *LFM2.5-2.6B, describes land use*; EUNIS habitats, photo captions: *LFM3-VL-2B captions*; WorldCover land cover, corpus sentences: *LFM2.5-2.6B, describes land use*.

- **The texts carry signal about the land.** On macro F1, which weighs every class alike, the language model beats the majority class in 0 of 3 evals, nearest neighbours in 0 of 2.
- **Two ways to read a text.** Nearest neighbours, which learn from texts of other regions, score above the zero-shot language model, which learns nothing, on micro F1 in 0 of 2 evals.

## What changes the signal

The language model on other kinds of text: sentences a labelling model kept as describing land use against the others, and non-English sentences, machine-translated into English, against English sentences. The two groups of each pair are scored on the same cells and at the same class mix:

![Language-model micro F1 at level 1 per eval and labeller, beside each group's majority class: land-use sentences against the others, and non-English translated sentences against English ones of the same cells.](assets/results/texts.png)

*Figure: one row per eval and labeller; dots and diamonds are the language model's level-1 micro F1 with its 95% interval, ticks of the same colour the majority class of that group, both on the cells the pair shares and at one class mix; 3 texts per group.*

**Same cells, same class mix.** Each pair keeps only the texts in the H3 cells (resolution 5, about 250 km²) that hold texts of both groups. Each text is then weighted so both groups have the same mix of true classes: a text's *class set* is its set of level-1 true classes, and it weighs that set's share among the pair's kept texts together, divided by the set's share in its own group (a set found in one group only weighs 0). Micro and macro F1, their 95% intervals (texts resampled, each keeping its weight) and the majority class (the class the most weight holds) all count each text with its weight; the truth, the model and the scoring are the same for both groups. Not held equal: which polygons and what the sentences say, and for translation, the countries and languages. Each group's scores are in `analyses/balanced/metrics.parquet`.

- **Sentences labelled as describing land use against the others**: micro F1 +0.000 to +0.000 against the other sentences, per eval and labeller.

## Using the data

```python
from datasets import load_dataset

scores = load_dataset("NoeFlandre/PAMPA-Assessment", split="train")  # the `results` config
answers = load_dataset("NoeFlandre/PAMPA-Assessment", "llm_predictions", split="train")
eunis = answers.filter(lambda row: (row["task"], row["pool"], row["labelling_round"]) == ("eunis", "yes", "lfm25-dspark-p2fb4856"))
```

Three configs:

- `results` (the default): every score in one table, one row per pool, `method` (`llm` for the language model, `knn` for nearest neighbours per text, `knn_places` for nearest neighbours per place), `k` (empty for `llm`) and `level`, with the `texts` scored, micro and macro F1 with the ends of their 95% interval (`_low`, `_high`: percentiles of 1,000 bootstrap resamples of the texts scored), the same for the `baseline` (always the most common true class, named in `baseline`), and `labels`, the number of classes macro F1 averages over (every class in the truth or the answers at that level). `texts` is the whole sample for `llm`; `knn` and `knn_places` score only their test texts or places, those in the 20% of held-out regions (2 to 2 texts per pool).
- `llm_predictions`: the language model's answer to every text.
- `knn_predictions`: the nearest neighbours' answer to every test text.

Every row starts with the columns that name its pool and inputs: `task`, `unit`, `pool` (empty for photos), `labelling_round` (sentences) or `captioner` (photos), `source_dataset` and `source_revision`, `model` and `model_revision` (the model that answers). To read many files, download the repository once with `snapshot_download` and read them locally.

## Dataset structure

One folder per pool, `<task>/sentences/<pool>/<labeller>/` or `<task>/photos/<captioner>/`: for example `eunis/sentences/yes/lfm25/` holds the EUNIS eval of the sentences LFM2.5-2.6B labelled as describing land use, and `worldcover/photos/gemma4/` the WorldCover eval of the Gemma 4 captions. Each folder has its card and `summary.json`, then one subfolder per method, each with its answers (`predictions.parquet`) and scores (`metrics.parquet`): `llm/` the language model, `knn/` and `knn_places/` the nearest neighbours per text and per place, `location/` and `location_places/` the same by location only. `analyses/` holds the slices (scores by source, noise filters, landscape score, shared sentences) and `assets/` the folder's maps; each folder card lists its files. `results/` holds the default config; `assets/` the figures of this card.

<details>
<summary>Data fields</summary>

The columns of the `llm_predictions` config:

| Column | Meaning |
|---|---|
| `id` | Sentence id in the source corpus |
| `text` | The sentence given to the model |
| `region` | Region of the source corpus |
| `polygon_id` | OpenStreetMap polygon the sentence describes |
| `cell` | H3 cell (resolution 5) used for sampling |
| `lat` | Latitude of the place |
| `lon` | Longitude of the place |
| `round` | Sampling round of the sentence in its cell |
| `position` | Position in the sampling order (0 to 99,999) |
| `gold_codes` | True classes, as EUNIS map codes |
| `gold_identifiers` | True classes, as EUNIS identifiers |
| `raw_output` | Full model answer |
| `finish_reason` | `stop` (answer ended) or `length` (cut at the token limit) |
| `predicted` | Classes the model named that exist in the list |
| `invalid` | Names the model gave that are not in the list |
| `parse_error` | Empty, `truncated` or `no_final_line` |
| `prompt_version`, `model`, `model_revision`, `source_revision`, `seed`, `engine`, `gpu`, `created_at` | Run details: prompt, model, source, seed, engine, GPU, time |

*Table: one row per column or group of columns, with what it holds.*

</details>


## How the evaluation works

- **Texts.** English corpus sentences from [`NoeFlandre/PAMPA-Corpus`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) at tag `v2.2` (revision `2d89d7c`), linked to one OpenStreetMap polygon and split by a labelling model (LFM2.5-2.6B or Gemma 4 E4B-it) into those that describe land use (`yes`) and the others (`no`); the same sentences machine-translated from other languages; and captions by Gemma 4 E4B-it and LFM3-VL-2B of the same photos, from [`NoeFlandre/PAMPA-Photos`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) at tag `v2.0` (revision `f5e6790`). The photo results were computed at revision `67fb36d`, which each pool's `summary.json` names; the history rewrite of `v2.0` removed that revision, and its captions are the ones at `v2.0`. `eunis/sentences/yes/lfm25/` uses Corpus `v1.3` (revision `a631910`) and `eunis/sentences/no/lfm25/` uses Corpus `v2.1` (revision `890a7cc`), not `v2.2`.
- **Truth.** A sentence's truth is every class covering at least 10% of its place's polygon; a photo's is the class of the pixel under it.
- **Sample.** 100,000 texts per pool, spread over the map: H3 cells (resolution 5) take turns in a fixed random order (seed 42).
- **Nearest neighbours.** Each test text takes the classes of its k most similar texts from other regions (H3 resolution 2, 20% of regions held out), by [`microsoft/harrier-oss-v1-0.6b`](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings; a class wins with 50% of the votes. k in 1, 5, 10, 25, 50; this card shows k = 25 for every method and eval, fixed in advance and not tuned on the test texts, and the tables keep every k. Per place, a polygon's texts are pooled into one vector.
- **Location only.** The same test with the text never read: each test text takes the classes of the k training texts closest on the map, by the same rule as nearest neighbours by text (a class wins with 50% of the votes, else the most held class; same split, k and scores). The gap to nearest neighbours by text is what the words add.
- **Language model.** Zero-shot, the full class list in the prompt, greedy decoding (`Qwen/Qwen3.5-9B` at `c202236`, `vllm==0.34.0`).
- **Majority class.** Always answers the most common true class of the texts scored.
- **Scores.** Micro F1 pools every answer; macro F1 averages over classes, so rare classes count as much as common ones. Intervals: 1,000 bootstrap resamples of the texts; overlapping intervals are not told apart.
- **Models.** Folders and the `captioner` column name the labelling and captioning models by alias: `gemma4` is [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it), `lfm25` is [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) and `lfm3_vl` is [`LiquidAI/LFM3-VL-2B`](https://huggingface.co/LiquidAI/LFM3-VL-2B), at the revisions the source datasets' cards give.

## Limitations

- **The truth is a model too.** Both maps classify satellite data, with their own errors, and a polygon is larger than what one sentence speaks of.
- **Two probes of the signal.** One language model with one prompt, zero-shot, and one embedding model; other predictors may find more, so the scores are a lower bound on what a text says.
- **English text, uneven coverage.** Places with few texts stay thin; translated runs cover the other languages.
- **Nearest-neighbour k** is chosen on the test set; every k is in the `results` config.
- **Pinned inputs.** The scores describe Corpus `v2.2` (`eunis/sentences/yes/lfm25/` uses `v1.3` and `eunis/sentences/no/lfm25/` uses `v2.1`) and photos `v2.0`, not later releases.

## License

The results are released for research; the code is MIT ([`packages/assessment`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/assessment)). Texts inside the predictions keep their own licenses: see the [corpus card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) and the [photo dataset card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos). The [EUNIS habitat maps](https://zenodo.org/records/16985100) and ESA WorldCover 2021, which give the truth classes, are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) (WorldCover: © ESA WorldCover project 2021, contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium). To have a text removed, open a discussion on this repository.

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/PAMPA/releases):

<details>
<summary>Every Hub tag</summary>

One row per Hub tag:

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v2.2 | 2026-12-19 | Nearest neighbours and location only learn from the 100,000-text sample alone. The card shows the held-out regions and every method against k | [`v3.0.0`](https://github.com/NoeFlandre/PAMPA/releases/tag/v3.0.0) |
| v2.1 | 2026-12-12 | A lighter card: the results in two figures, every number in the `results` config; the `predictions` config is `llm_predictions`; nearest-neighbour tables name the embedding model | assessment-v2.1 |
| v2.0 | 2026-12-11 | One naming across the PAMPA datasets, one subfolder per method, three configs (`results`, a new table of every score), `CITATION.cff` and a STAC Collection, the code commit in every table's footer, a card around the land signal in a text | assessment-v2.0 |
| v1.4 | 2026-12-10 | The Results say which corpus and photo releases the scores describe | v1.0.0 |
| v1.3 | 2026-12-09 | An intro sentence and a caption with units for every table and figure | v1.0.0 |
| v1.2 | 2026-12-09 | One config per kind of table, each row tagged with its folder and inputs | v1.0.0 |
| v1.1 | 2026-12-04 | Each sentence pool's corpus revision and full pool size | v1.0.0 |
| v1.0 | 2026-12-02 | The land-use pools, the labelling comparison and the comparison card | none |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

</details>

## Citation

```bibtex
@misc{flandre2026pampaassessment,
  author       = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  title        = {PAMPA Assessment},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment}}
}
```
