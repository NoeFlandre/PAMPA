# Evaluation with Qwen3.5-9B

The model reads one text, a corpus sentence or a photo caption, and names the land classes of the place it
describes. Two maps give the truth: the EUNIS habitat map, whose finest-level answers roll up to coarser levels,
and ESA WorldCover 2021 (one level). The published runs were made on Grid'5000. Only two steps need a GPU, the
language model's answers and the embeddings: the others run [on a normal computer](#on-a-normal-computer).

Every command and its options are on the [Commands](commands.md) page.

The pipeline below is written for the EUNIS corpus pools. The other pools differ only in how the pool is built:

| Pool | Built by | Truth |
|---|---|---|
| EUNIS, corpus sentences (`yes`, `no`) | `prepare` | the EUNIS shares of the sentence's polygon, every class at 0.1 or more |
| EUNIS, translated and matched English | `prepare-translated` | the same |
| WorldCover, corpus sentences | `prepare-worldcover` | the WorldCover shares of the polygon, every class at 0.1 or more, read through a VRT on ESA's public bucket |
| EUNIS, photo captions | `prepare-photos`, then `photo-root` per captioner | the EUNIS pixel under the photo |
| WorldCover, photo captions | `prepare-photos-worldcover`, then `photo-root` | the WorldCover pixel under the photo |

The corpus publishes the polygons' labels of both maps, one row per polygon, for anyone to use:
`polygons/eunis/` and `polygons/worldcover/`, one file per file of `polygons/shapes/`.
`pampa-assessment label-corpus-eunis` writes the EUNIS ones from the wall-to-wall map (`eunis.label_corpus`:
each polygon projected to the map's EPSG:3035 and read whole; on 20,000 polygons of Corpus v4.0.2 it gives
the published labels exactly). `label-corpus-worldcover` writes the WorldCover ones with the same code and VRT
as the WorldCover pools (`worldcover.label_corpus`), in the same layout (`labelling.label_table`).
`publish-corpus-labels --labels eunis|worldcover` sends either folder in one commit, to a new pull request of
the corpus or to an open one (`--pr N`), once the polygons it was read from are those of the target.

## Pipeline

1. **Pool** (`pampa-assessment prepare --round <round> --landuse yes|no`): English
   sentences (`translation = original`) that the labelling round marks `yes`
   (or `no`), linked to exactly one polygon with an EUNIS label
   (`polygons/eunis/`). Rounds: `lfm25-dspark-p2fb4856` (the default) and
   `gemma4-e4b-p2fb4856`. Source: `NoeFlandre/PAMPA-Corpus` at `2d89d7c`
   (v2.2). Gold codes are the classes whose share is at least 0.1. Each sentence
   gets its H3 cell at resolution 5, from its coordinates.
2. **Order** (`round_robin`): seeded round-robin across H3 cells. Every round
   takes one sentence per cell that still has sentences, so any prefix stays
   balanced. The run keeps the first 100,000 positions.
3. **Answer** (`pampa-assessment work`): vLLM, greedy, repetition penalty 1.1, the chat
   template's thinking mode off, up to 4,096 new tokens. Prompt `zero-shot-v2`:
   the habitats of the area around the place, one line per class with its full
   EUNIS path, the unnamed map classes described, `NODATA` left out. The answer
   is the last `FINAL:` after any `</think>`.
4. **Score** (`pampa-assessment finalize`): micro and macro F1 at levels 1, 2 and 3 on
   the first 1,000, 10,000 and 100,000 positions, against an always-most-frequent
   baseline. A parent class is positive when any of its children is positive.
   Every F1, the model's and the baseline's, here and in the nearest-neighbour,
   per-place and per-language tables, has its 95% percentile bootstrap interval
   in `<column>_low` and `<column>_high` (1,000 resamples of the texts with
   replacement, fixed seed); the cards print it in brackets after the score.
   The record in `summary.json` names the model and its revision.
5. **Publish** (`pampa-assessment publish`). Every command that writes to the Hub opens a
   pull request for the dataset's owner to merge, and prints its URL. With `--pr refs/pr/N` it
   reads that open pull request and adds to it instead. Nothing is committed to main, and a
   version is tagged by hand once its pull request is merged. One Hub folder per pool, named after the
   pool and the model that labelled it (`eunis/sentences/yes/lfm25/`, `eunis/sentences/no/lfm25/`,
   `eunis/sentences/yes/gemma4/`; photo and WorldCover runs name their own folder). Each
   folder holds its card and `summary.json`, then one subfolder per method, each with its
   `predictions.parquet` and `metrics.parquet`: `llm/` (the language model), `knn/` and
   `knn_places/` (nearest neighbours by text, per text and per place), `location/` and
   `location_places/` (by location only); then `analyses/balanced/` (the paired scores of
   the root card's texts chart) and `assets/` (the maps). `layout.py` names every file, and
   each folder card lists its subfolders in a "Files" table. `publish` sends no card: `refresh-card`
   and `folder-cards` (below) write it from the published scores.
   `pampa-assessment publish-comparison --root <lfm-yes> --root <lfm-no> [--root <other-yes>] [--pr refs/pr/N]`
   publishes several pools in one commit, with the drawing at the top of the root card, and
   removes files of earlier layouts. It never sends the root card's text. Every folder table goes
   up with its inputs as its first
   columns (`configs.TAGS`: task, unit, pool, labelling round or captioner, source dataset
   and revision, language model and revision), read from the folder's `summary.json`.
   `pampa-assessment retag` writes these columns again in the tables already on the Hub.
   `pampa-assessment refresh-card [--pr refs/pr/N]` opens a Hub pull request (or adds to
   the open one `--pr` names) that redraws the result charts the root card shows, every folder
   card and `results/metrics.parquet` (every pool's language-model, nearest-neighbour
   and per-place scores in one table, the default `results` config) from the pools already
   on the Hub, reading only their small files (summaries, metrics, nearest-neighbour
   scores). No command writes the root card's text: it is
   edited by hand on the Hub, and the refresh only checks it. A new pool folder is added by hand to
   the `configs` at its top. Root figures under `assets/` that the card no longer shows are deleted in
   the same commit. The refresh refuses a root card that links to a file the dataset
   lacks, and the commit is refused if the dataset changed while it was being rebuilt.
   `pampa-assessment folder-cards` opens a pull request with only the folder cards and the
   deletion of files outside the layout.
   `pampa-assessment held-out --snapshot <dir> [--pr refs/pr/N]` scores each pool's
   language-model answers again on its nearest neighbours' test texts alone, with their own
   majority-class baseline, into `llm/held_out.parquet`, in one commit. The root card's
   results chart reads it, so all four of its methods score the same texts.
   `pampa-assessment balanced --snapshot <dir> [--pr refs/pr/N]` writes
   `analyses/balanced/`: each pair of sentence pools scored on the cells both hold, at one
   class mix.
   `pampa-assessment root-files --snapshot <dir> --version <version>` writes the root
   `CITATION.cff` and STAC Collection into a download of the dataset.
6. **Maps** (`pampa-assessment redraw-maps --snapshot <dir> [--pr refs/pr/N]`):
   every map of every folder is drawn by one function (`worldmap.plot`), in the look all
   PAMPA maps share (`pampa_common.worldmap`): white paper, light grey land, the Equal
   Earth projection, green values and a quiet key below. This command downloads the
   published predictions, summaries and KNN regions once, reads the sample's polygons
   from the corpus at the revision each folder names, redraws every `assets/*.png` and
   sends them to a pull request in one commit, leaving the cards untouched. `finalize`
   draws the same maps for one run root, with the polygons `sample-shapes` kept there.

## Land-use comparison

The same run on the two pools of the default round, and on the yes pool of the
Gemma round, to see whether the labelling changes the downstream scores. Only
the pool differs: the source, model, prompt, sample size and seed are identical.
Each run has its own root on the home compute site: one for LFM yes, one for LFM
no and one for Gemma yes. Each root keeps its own order, queue, results and
final. The code and the model live once in the first root; the other roots link
to them.

The no pool of the Gemma round was run later, the same way. Every pool, yes or no, has
the model experiment and both nearest-neighbour experiments.

Unparsable or truncated answers count as empty predictions, and the reason is
recorded.

## Labelling rounds: the yes pool of each round

Each round picks its own yes pool, with the same rules, seed and sample size, so
only the labeller differs. Gemma's 4,652,060 failed rows (mostly unclosed
thinking) are not in its pool.

| | LFM (`lfm25-dspark-p2fb4856`) | Gemma (`gemma4-e4b-p2fb4856`) |
|---|---|---|
| Yes sentences in the round | 31,942,259 | 34,681,125 |
| Sentences in the pool | 2,031,536 | 2,228,299 |
| Sample | 100,000 | 100,000 |
| Truncated answers in the sample | not recorded | 324 |

Model scores on the 100,000 sample (micro / macro F1):

| Level | LFM yes | Gemma yes | LFM baseline | Gemma baseline |
|---|---|---|---|---|
| 1 | 0.354 / 0.207 | 0.351 / 0.206 | 0.320 / 0.041 | 0.318 / 0.041 |
| 3 | 0.201 / 0.015 | 0.194 / 0.015 | 0.304 / 0.003 | 0.302 / 0.003 |

The two rounds score within 0.01 of each other at both levels.

The LFM pool was rebuilt at v2.2 and is identical to the v2.1 pool it was scored
on: same ids, polygons and gold codes.

## Pinned inputs

All in `settings.py`: source dataset revision `2d89d7c` (v2.2), model
`Qwen/Qwen3.5-9B` at `c202236` (bfloat16), `vllm==0.34.0` (locked in `uv.lock`,
extra `gpu`), seed 42.

Prompt and model were chosen on the first 1,000 sentences. Micro F1 at level
3: LFM3-1.7B with prompt v1 0.097, with v2 0.160; Qwen3.5-9B with v2 0.159,
but 0.352 at level 1 against 0.220. Gemma 4 26B-A4B with v2 scored close to
Qwen (0.331 at level 1) and needs 80 GB GPUs.

## Nearest-neighbour test

A second test of the corpus, with no language model. Each sentence's H3 cell
has a resolution-2 parent (about 87,000 km²); a seeded 20% of those parents
are test regions. Test sentences are the 100,000 LLM-eval sentences inside
test regions; neighbours are the other sample sentences, outside them, minus any
sentence whose text also appears in test. Every method learns from the sample
alone, the texts the language model reads. Vectors are `harrier-oss-v1-0.6b`
embeddings, the model of the corpus's `embeddings/`. A test
sentence takes every class held by at least half of its k nearest neighbours
(cosine), or the most held class, for k in 1, 5, 10, 25 and 50; scoring is the
same as for the LLM.

```bash
# Home site, one job after the other, each appending to the default root
bash <code>/scripts/g5k/run.sh knn-vectors
# GPU job: embed the sample texts the corpus has no vector for (a no-op when none)
bash <code>/scripts/g5k/run.sh knn-embed --model-dir <harrier>
bash <code>/scripts/g5k/run.sh knn
```

`knn` refuses to run while any test sentence has no vector, so a skipped
`knn-embed` cannot shrink the test set unnoticed.

The search runs on one GPU by default. `--device cpu` runs it on the processor.

## Nearest neighbours per place

Experiment 3 repeats the same split and vote per place: a place is one polygon,
its vector the re-normalised mean of all its sentences' vectors. Test places are
the polygons of experiment 2's test sentences, rebuilt from their sample
sentences; neighbour places come from the other regions,
and a test polygon is never a neighbour. Scores are given for all places and by
sentences per place (1, 2–4, 5–19, 20+), for every k.

```bash
bash <code>/scripts/g5k/run.sh knn-places
```

`finalize` and `publish` (also through `run.sh`) add the files and, for
experiment 2, the split map, for each of `<root>/knn` and
`<root>/knn_places` that exists.

## Location only

Do the nearest neighbours read the text, or the place? Similar texts often come
from nearby places, which share their land. This baseline (`location`) repeats
experiments 2 and 3 with the text never read: a text's vector is its point on
the unit sphere, at the centre of its H3 resolution-5 cell (about 9 km across:
every pool keeps the cell, not always the coordinates), so its nearest
neighbours are the training texts closest on the map (great-circle distance; a
k-d tree, exact, on the CPU). Texts of one cell share a point, and the search
breaks their ties in a fixed order. Everything else is the text test's: the same test texts, training pool
and held-out regions, so the closest neighbours lie outside the test text's
region too, the same copy rule, vote, k values and scores. Each row keeps its
own point, even when another row elsewhere has the same text. A place's point is
the mean of its texts' points, normalised again.

1. **Search** (`knn_geo.sh --pool <folder>`, one CPU job per run root, minutes):
   stages the root's order, legend and run record in node storage, runs `knn-geo`, and sends to a pull request `<folder>/location/` (and, for
   sentence pools, `<folder>/location_places/`): predictions, metrics and a
   summary with the median distance to the closest training text. Nothing comes
   back to the home but the logs.
2. **Compare** (`pampa-assessment location-gap --snapshot <dir>`, any machine): reads
   the text and location answers of every pool and writes `gap.parquet` beside each
   (per level and metric: both methods at the card's k, 25, text minus location, with a 95%
   paired bootstrap interval over the same test texts), in one commit.

```bash
GR_ROOT=<root> oarsub -q abaca \
  -p "gpu_count=0 AND memnode>=65536" -l nodes=1,walltime=1:00 -n gr-knn-geo \
  -O pampa-logs/PAMPA-Assessment/%jobid%.out -E pampa-logs/PAMPA-Assessment/%jobid%.err \
  "bash <code>/scripts/g5k/knn_geo.sh --pool eunis/sentences/yes/lfm25"
```
## On a normal computer

Every step that runs no model fits in 16 GB of memory. The largest ones, measured in December 2026 on 4 cores,
on tables with the row counts of the full datasets and no download:

| Step | Reads | Time | Memory |
|---|---|---|---|
| `prepare --landuse no` | 108.6 million sentences | 2 min 38 s | 5.4 GB |
| `prepare-worldcover --landuse no` | 108.6 million sentences | 1 min 52 s | 4.9 GB |
| `prepare-translated --task worldcover` | 108.6 million sentences | 2 min 30 s | 6.7 GB |
| `prepare-photos` | 9.0 million captions of each model | 31 s | 3.6 GB |
| `prepare-photos-worldcover` | 9.0 million captions of each model | 29 s | 3.8 GB |
| `knn --device cpu` | 18,552 test texts, 78,326 others | 15 s | 1.3 GB |
| `knn-places --device cpu` | the same | 7 s | 1.3 GB |
| `finalize` | 100,000 answers | 25 s | 1.3 GB |

The times leave the maps out: reading a photo's or a polygon's classes on them comes on top.

Every week, `make limits` runs `prepare`, `prepare-translated`, `prepare-photos` and both searches on made-up data, and
fails when one needs more memory or time than its limit (`tests/limits/steps.py`).

A published pool's nearest neighbours can be checked without its run root:

```bash
pool=worldcover/sentences/yes/lfm25
pampa-assessment knn-root --root check --pool $pool     # the sample and its true classes, from the published answers
pampa-assessment knn-vectors --root check --files 1     # the texts whose vector is in the corpus's first file
pampa-assessment knn-compare --root check --pool $pool  # the processor's neighbours beside the published ones
```

This takes under a minute and one download of 0.4 GB. Without `--files`, `knn-vectors` reads all 47 GB, 3 GB at a
time, and `knn --device cpu` then gives the scores, which `knn-compare` sets beside the published ones too.

The neighbours are not all the same, for two reasons. The GPU rounds each similarity to half precision. And the
published runs embedded their texts again with the same model instead of reading the corpus's vectors, so each
similarity differs by about 0.001. Those vectors were not kept, so no exact comparison is possible. With the
commands above, the processor finds 99.6% of the published neighbours.

The `yes` pools' vectors are in the corpus. The `no` and photo pools' are not, so their texts must be embedded first.

## Translated sentences

Every run above reads sentences written in English (`translation = original`). The
translated runs read the others: sentences the corpus machine-translated into English
with NLLB-200 3.3B (`translation = nllb`), whose English (`text_en`) becomes the
sentence the model reads. The original sentence and its NLLB source language are kept
as `source_text` and `language`. Everything else is the run's usual pipeline: the yes
pool of a labelling round, one polygon, the gold, the sampler (seed 42, 100,000
sentences), the model, the prompt, both nearest-neighbour experiments and the scores.

Translated sentences come from other places than English ones. Each translated run
therefore has a matched run: English sentences of the same pool rules from the H3
cells of the translated sample, in the same round-robin order (`matched_order`). Both
are scored per source language too, for the eight most common languages
(`languages.parquet`, and `knn/languages.parquet` for the neighbours).

| Folder | Sentences | Map |
|---|---|---|
| `eunis/sentences/translated/{lfm25,gemma4}` | translated | EUNIS |
| `eunis/sentences/matched/{lfm25,gemma4}` | English, same cells | EUNIS |
| `worldcover/sentences/translated/{lfm25,gemma4}` | translated | WorldCover |
| `worldcover/sentences/matched/{lfm25,gemma4}` | English, same cells | WorldCover |

Neighbour vectors come from the corpus: `embeddings_en/` (keyed by the SHA-256 of
`text_en`) for translated sentences, `embeddings/` for English ones; the texts without
one (Gemma's yes sentences that LFM did not mark) are embedded in the job with the
same model. Neighbours train on the sample alone, so `scripts/g5k/knn.sh` runs them in
node-local storage on one GPU.

```bash
# A CPU node with the disk for one local copy of the
# corpus (snapshot of data/, labels/<round>/decisions.parquet and polygons/), then
# both roots of one round and task
pampa-assessment prepare-translated --source <copy> --round <round> --task eunis \
  --translated <node>/tr-eu-tr-lfm --matched <node>/tr-eu-en-lfm
# The EUNIS pools (several GB) are kept off the homes, for example on another
# site's home; each root's order, legend and record go to every site, with
# code -> ../<code>, model -> ../gr-eval/model, and a HOLD file at home so the
# launcher scores but does not publish
GR_ROOT=<root> bash <root>/code/scripts/g5k/dispatch.sh start
GR_ROOT=<root> bash <root>/code/scripts/g5k/knn.sh
# Once both are in: score and publish each root, then the folder cards, all in one pull request:
# the first publish prints its URL, whose number is the N of the next commands
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh finalize
GR_ROOT=<root> bash <root>/code/scripts/g5k/run.sh publish [--pr refs/pr/N]
pampa-assessment refresh-card --pr refs/pr/N
```

Workers are named after their run (`pampa-assessment-<root>.<cluster>`), so the launchers of
runs going on at the same time each see and cancel only their own.
