# Pipeline

Code layout:

```
pampa_corpus/
  cli.py                    command line
  hub.py, bucket.py         Hugging Face Hub I/O, and the private buckets the jobs share
  workqueue.py              work shards that GPU jobs claim from a bucket
  contracts.py              what every table must hold before a release is uploaded
  geofabrik.py, extract.py  the Geofabrik extracts, and the polygons of one (osmium export)
  rebuild.py                the release from the extracts and texts/
  rebuild_check.py          a region rebuilt and compared with a release
  normalize/                languages, regions, OSM helpers (pure)
  build/                    assemble (one row per polygon, row ids), write (shards), release (the dataset's names)
  label/, translate/, embedding.py, pca.py    the models' passes, each a Grid'5000 job
  leftovers.py              the texts v3.0 left unsplit, made into sentences for v4.0
  lengths.py                text lengths at the language-identification stage
  next_release.py           a release's pull request, read as a release for its card
  publish/                  stats, geo (map maths), figures (matplotlib), card rendering, stac, citation, report
  explorer.py               the data and the app of the explorer Space
  relevance_benchmark/, translation_benchmark/    the two benchmarks of benchmarks/
```

```
Geofabrik extracts ──extract──▶ polygons, with their attributes and centroids
texts/ ─────────────────────────▶ links from each text to its polygons
the release's rows ──rebuild──▶ out/data/<source>/<language>/train-*.parquet, out/polygons/shapes/
labels, translations, vectors ─▶ labels/, embeddings/, embeddings_en/ (each a job of its own, below)
card-render ───────────────────▶ README.md, assets/, stac/collection.json
```

`pampa-corpus rebuild` makes the release from the
[Geofabrik extracts](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts) and `texts/`
(see [The fetched text](#the-fetched-text-texts)). Extracts overlap (`italy` and `centro`, borders): each polygon
keeps the smallest extract that holds it. A text's `polygon_ids` are sorted; the first gives the row's region,
place, name, tag and area. The country and continent come from the place (`lat`, `lon`) and the Natural Earth
borders, as in PAMPA Photos. Shards are sorted by region, so a region filter reads few row groups. The labels are
not in `data/`: they live in the labelling round's folder (see [Labelling rounds](#labelling-rounds)).

Every command and its options are on the [Commands](commands.md) page.

Up to v4.0.2 the corpus was built from `sources/`, copies of three upstream datasets, with `pampa-corpus run`
(stage, meta, rows, shards, card). That code is at commit
[`dd5e30d`](https://github.com/NoeFlandre/PAMPA/tree/dd5e30d/packages/corpus).

## Labelling rounds

A round is one labelling of the corpus: a model, a draft, a prompt and the parser that reads its output.
Its name is the model slug and the prompt's sha256, e.g. `lfm25-dspark-p2fb4856`. Its folder is its model's short
name: `lfm25` or `gemma4`.

```
labels/rounds.json                         the registry: each round's configuration and code commits
labels/<model>/decisions.parquet           id, text_sha256, decision (yes / no / failed), failure, answer
labels/<model>/raw/train-*.parquet         text_sha256, raw_output, finish_reason, truncated, generated_tokens
labels/agreement.json                      the two rounds' agreement, where both decide
```

A second round adds a folder without touching the first. Every other folder is at the top: `data/`, `texts/`,
`embeddings/` and `embeddings_en/` (the relevant sentences' vectors and those of their English translations, one per
distinct text), `polygons/` (shapes in `polygons/shapes/`, EUNIS and WorldCover shares in `polygons/eunis/` and
`polygons/worldcover/`, from the Assessment package's `pampa-assessment label-corpus-eunis` and
`pampa-assessment label-corpus-worldcover`), `assets/`.

A row's label is its `decision` in a round, joined on `id`. The decisions are one file, the raw outputs many shards.
Round 1 (LFM2.5) is the corpus's original labels.
`label.attach.corpus` gives any pipeline the rows with their relevant flag: the release's `landuse` column before v2.0, the current
round's `yes` decisions from v2.0 on.

Round 1 was built once (v2.0); the code that joined the corpus to the generations and migrated `data/` is in
git history, at [`df5719c`](https://github.com/NoeFlandre/PAMPA/tree/df5719cd1a8a5cfc907cfe3dd3df07a8cca6a21d/src/georeset/label).

A release never removes a round already on the Hub: `labels/` is added to, and the registry keeps every round.

### Repairing failed labels

`pampa_corpus.label.repair` gives every sentence of a release a decision from both rounds
([ADR 0004](adr/0004-repair-failed-labels.md)), each round in its benchmarked mode: Gemma as its round ran
(thinking), LFM2.5 not at all (its retries failed the benchmark). Each GPU job is one shard of one round: it reads `unlabelled/`
of v3.0, labels its share of LFM2.5's failed texts (for Gemma, also reads its share of Gemma's `raw/`
files again) and commits its result files to a staging pull request of the dataset
(`repair/<kind>/shard-NNNNN-of-MMMMM.parquet`). A shard already staged is skipped.

```bash
pampa-corpus repair-open                                   # the staging pull request's number
MODES="gemma4 gemma4-direct" bash scripts/g5k/repair_benchmark_job.sh  # GPU job: modes scored first
MODES=lfm25 CUT_ONLY=1 bash scripts/g5k/repair_benchmark_job.sh           # LFM2.5's sampled retry, on its cut items
MODES=gemma4 LIMIT=2000 RUNNING="64 128 256 0" [DRAFT=1] bash scripts/g5k/repair_benchmark_job.sh  # speed canary (#149)
ROUND=gemma4 PR=<n> COUNT=8 bash scripts/g5k/repair_submit.sh 0 3  # on each site's frontend, its shards
PR=<n> bash scripts/g5k/leftovers_plan_job.sh                      # GPU job: the rows, edits and texts v4.0 adds
ROUND=gemma4 PR=<n> COUNT=16 JOB=leftovers bash scripts/g5k/repair_submit.sh 0 3  # their shards, a slice per site
ROUND=gemma4 PR=<n> COUNT=16 JOB=repair_residual bash scripts/g5k/repair_submit.sh 0 15  # after the shards
```

v4.0 also adds what v3.0 left out (`pampa_corpus.leftovers`). `leftovers-plan` makes rows of the texts the splitter
left whole: each `osm_description` tag is one sentence, each readable website page is split with SaT, and Wikipedia
and Wikivoyage paragraphs are left out (their places nearly all have sentences from another edition). It strips the
edit link (`[ edit ]`, `[ edit | edit source ]`) that starts some Wikipedia and Wikivoyage sentences. It stages the
new rows, the edits and the distinct texts to label under `repair/leftovers/`, and `leftovers-shard --round` labels
its share of those texts in one round (`repair/<round>-leftovers/`).

`repair-residual` labels again, in each round given, the texts that no staged verdict decides (for Gemma, also
the sentences of `data/` whose stored output still fails). `repair-assemble`
(`repair_release.py`, a one-time migration from v3.x, kept in git history at
[`e515977`](https://github.com/NoeFlandre/PAMPA/blob/e5159772/packages/corpus/src/georeset/repair_release.py), the code that
built v4.0) then moved LFM2.5's failed rows and the new rows into `data/`, applied the edits,
deleted `unlabelled/`, gave each round's `decisions.parquet` a row per sentence and an `answer` column
(`reasoned` or `direct`), rewrote each round's `raw/` with one output per text in the same columns
(LFM2.5's `generated_tokens` and the last output of each text it failed on, from the per-source generations it was
first run in), parsed every output again to check the decisions (a one-off count, dropped in v5.0), recorded each round's GPU-hours in `rounds.json` (first
to last output of each job, summed; null where unknown), and opened the release's pull request on the Hub. Since
v4.0, `labels/<model>/raw/` holds every output, so nothing reads those per-source generations any more.

### Translations and vectors of the release's new rows

The rows `repair-assemble` added or edited had no translation, and the vectors of the texts it edited or removed
no longer match a sentence. Both are filled in the release's pull request with the same models and settings as
the rest, on Grid'5000. The GPU jobs claim work shards from the bucket themselves, so any number of them
can run on any sites at once:

```bash
PR=<n> FOLDER=embeddings bash scripts/g5k/embed_plan_job.sh  # meanwhile: `embeddings` needs no translation
PR=<n> bash scripts/g5k/plan_job.sh               # CPU job: plan only the rows with no `translation`
MINUTES=330 bash scripts/g5k/translate_job.sh      # GPU jobs (6 h walltime), as many as free GPUs; convert_model.sh first
PR=<n> bash scripts/g5k/translate_fill_job.sh     # CPU job: rewrite the data files holding them, one commit
PR=<n> bash scripts/g5k/embed_plan_job.sh         # CPU job: the relevant texts with no vector, the vectors no text needs
MINUTES=330 bash scripts/g5k/embed_job.sh          # GPU jobs (6 h walltime), as many as free GPUs
PR=<n> bash scripts/g5k/embed_fill_job.sh         # CPU job: one commit per vector folder
PR=<n> bash scripts/g5k/card_render_job.sh        # CPU job, last: the card, its figures and the STAC Collection
```

`FOLDER=embeddings` runs the plan and the fill of that folder alone. Its texts need no translation, so its
vectors can be planned, embedded and committed while the translation runs; the last `embed_plan_job.sh` and
`embed_fill_job.sh` then do only `embeddings_en`, since a folder already planned is not planned again.

The launcher (`configs/embed.toml`) asks `embed-pending` which work shards are still in the bucket, and
starts one `embed-work` job per free GPU until none is left. A shard that crashes three jobs is
[given up](https://noeflandre.github.io/PAMPA/common/dispatch/#work-that-is-given-up) and listed in the launcher's log.
The fill then refuses to run until the launcher, started again, has done it. The translation works the same way.

`translate-fill` (`pampa_corpus.translate.fill`) gives the four columns to the rows with none and leaves every other
row and file as it was. `embed-plan` and `embed-fill` (`pampa_corpus.embedding`) keep one vector per distinct text of
the relevant sentences in `embeddings` (`text_sha256`) and of their NLLB translations in `embeddings_en`
(`text_en_sha256`). A sentence is relevant when LFM2.5 said yes, or, from v4.0, when it gave no usable answer
and Gemma said yes. The files holding vectors no text needs are rewritten without them, the other files are
renamed on the Hub (copied, nothing uploaded), and the new vectors go in new files.

### Checking the translations' language again

`wrong_language` in `translation_flags` is the one check that depends on the language identifier. It is GlotLID
v3 (`model_v3.bin` at a pinned revision), the model of the corpus's `language` labels and of the benchmark.
Up to v4.0 the code loaded the repo's `model.bin`, which became v4 on 2026-12-10, so v4.0's new and edited rows
were checked with v4 ([#248](https://github.com/NoeFlandre/PAMPA/issues/248)). `translate-recheck`
(`pampa_corpus.translate.recheck`) runs v3 on every NLLB translation of `data/` on `main`, sets `wrong_language`
again in its place, and commits the rewritten files to a new pull request; no other column changes:

```bash
bash scripts/g5k/translate_recheck_job.sh       # CPU job, 2 GB of RAM per worker; then card_render_job.sh on its PR
```

## The fetched text: `texts/`

From v5.0 the Corpus is built from the Geofabrik extracts and `texts/`, the one input the extracts cannot give
back: the website pages, the Wikipedia and Wikivoyage articles and Wikidata facts, the OSM descriptions with
what the language and sentence models said about them, and the links from an article to its polygons. Up to
v4.0.2 they sat in `sources/`, one file per extract, so text held by two overlapping extracts was stored twice.
v5.0 repacked each upstream table into `texts/` without losing a row (the code is at
[`3c9eaf7`](https://github.com/NoeFlandre/PAMPA/blob/3c9eaf704da070d9bdc524cc1fae0e444e0bc626/packages/corpus/src/georeset/texts.py); its
checks are in `provenance/texts/<table>.json` at the v5.0 tag).

v5.1 gave `texts/` one folder per source (`website`, `wikipedia`,
`wikivoyage`, `wikidata`, `osm`) and one row per key. It leaves out the sentence tables (slices of the sections,
and `data/` holds the sentences), the first LFM2.5 labels (`labels/lfm25` replaces them), the `extracts` column,
columns that copy another or are always empty, and a second fetch of a key (it kept the page that loaded, the
newest article or fact, the longest section). It checked that every key kept one row, unchanged on the columns
it kept, then opened one pull request with `texts/README.md`. The code of that one-off is at
[`2a587a1`](https://github.com/NoeFlandre/PAMPA/blob/2a587a1e8cbceaaabb4ee69fdb6c78a9ff570fca/packages/corpus/src/pampa_corpus/texts.py).
What it left out stays at the v5.0 tag. `text-lengths` (`pampa_corpus.lengths`) measures each source's text at the
language-identification stage from `texts/`: an OSM description value, a website page, a Wikipedia or
Wikivoyage article and section (characters, words, percentiles and short-text shares, written to a JSON file).

```bash
PR=<n> WORKERS=16 bash scripts/g5k/rebuild_job.sh  # CPU job: data/ and polygons/shapes/ from the extracts
```

`rebuild` (`pampa_corpus.rebuild`) then builds v5.0 without `sources/`. The polygons come from `extract_all` on each
of the 386 extracts (one `osmium export`, the three selections), each with its centroid and area on an
equal-area plane centred on it, whichever source kept it. A website's polygons are those tagged with its URL;
an article's, those its fetch resolved (`texts/osm/wiki_links`, with OSM ids instead of libosmium's area ids,
#226); a description's, the polygon whose tag it is. The sentences, their labels, translations and vectors are
the release's, keyed by row `id`: each row finds its text again (its URL, its permalink's document, or its
description's id) and only its places change. Nothing is uploaded unless every row keeps its text and finds
its places, and every other column is unchanged; `provenance/v5/rebuild.json` reports what changed.
See [what a rebuild needs](#what-a-rebuild-needs) for its memory and disk.

## Checking a rebuild

`pampa-corpus rebuild-check` runs the same rebuild and compares its polygons and its sentences with a release. It
uploads nothing, and it ends with an error if one of them is not as published.

```bash
pampa-corpus rebuild-check --revision v5.3 --region andorra --neighbour cataluna --neighbour midi-pyrenees
pampa-corpus rebuild-check --revision v5.3 --carried 80  # the whole Corpus: all the extracts, 150 GB of disk
```

On Grid'5000, `scripts/g5k/rebuild_check_job.sh v5.3` runs the second one.

For one region it reads only that region's rows, and the few columns of `texts/` that the rebuild uses. On v5.3, the
263 polygons and 16,686 sentences of Andorra come out as published. 25 of the polygons are also in an extract of the
two neighbours, and Andorra keeps them because its extract is the smallest. The check has not been run on the whole
Corpus yet.

What to know when reading its result:

- **Neighbours.** A polygon on a border is in several extracts. Name the regions that overlap with `--neighbour`, or
  the polygons that a smaller neighbour keeps are reported as `only rebuilt`.
- **Texts published elsewhere.** A text is published in the region of its first polygon. The website of a restaurant chain
  can be named in Andorra and published in Catalonia. The check does not list such texts.
- **Texts without a sentence.** Some pages could not be fetched, and some languages are not in the Corpus. The
  check starts from the published sentences, so it does not list these texts either.
- **Carried texts.** The rebuild of v5.0 found 80 website pages with no polygon in the extracts. They keep their published ones
  ([#307](https://github.com/NoeFlandre/PAMPA/issues/307)). `--carried` says how many to accept. Andorra has none.
- **Models.** The sentences, labels, translations and vectors are not made again, because that needs a GPU. The check
  shows that no sentence changes its id or its text, so its label and its vectors still belong to it.
- **Last digits.** Two computers can round a centre or an area differently. Numbers that differ by less than one part
  in ten million are equal.

## What a rebuild needs

Every CPU step of a release is written to run on a computer with 16 GB of memory. Each one keeps its large inputs
on disk and reads them in pieces.

| Step | Command | Peak memory | Before | Measured on |
| --- | --- | ---: | ---: | --- |
| Read one extract | `rebuild` | 0.7 GB per worker | not measured | Denmark, 490 MB |
| Give polygons their places, write the outlines | `rebuild` | 5.7 GB | 14.2 GB | 4.8 million polygons |
| Largest table, English websites | `rebuild` | 8.1 GB | 26.9 GB | 17.0 million rows |
| English Wikipedia | `rebuild` | 5.9 GB | 22.8 GB | 8.4 million rows |
| Map of the raw extracts | `geofabrik-map` | 2.7 GB | over 18 GB | 648 million distinct polygons |
| The whole rebuild after the extracts, on a slice | `rebuild` | 6.6 GB | 16.5 GB | 1.3 million rows, 1.2 million polygons |
| Card numbers | `card-render`, `pca-propose` | 2.6 GB | not measured | 99 million rows |
| PCA maps | `pca-compute` | 5.8 GB | not measured | 20 million texts and 15 million translations |
| Explorer data | `explorer-build` | 11.0 GB | not measured | 20 million texts, 362,000 places, a sample of 1.5 million sentences |

"Before" is the code this version replaced, on the same input, except for the map, where the input was a quarter
of it. Memory is what the process and its children hold, without the files the system keeps in its cache. The
`rebuild` rows come from real slices of release v5.3, and both versions wrote the same files. The map, the card,
the PCA maps and the explorer were measured near the size of a release, with made-up texts and vectors. The real
extracts have 846 million distinct polygons. A full rebuild on the real files has not been run on such a computer
yet.

The explorer is the tightest step: close other programs before running it. It takes about 14 minutes on 4 cores,
without the download.

Every week, `make limits` runs the rebuild after the extracts, the map, the PCA maps and the explorer on smaller
made-up data, and fails when one needs more memory or time than its limit (`tests/limits/steps.py`).

The disk has to be larger than the memory. `rebuild` needs about 150 GB free. `card-render` and `pca-propose` download
about 20 GB, because they count the vectors without fetching them. `pca-compute` and `explorer-build` download the
vectors: about 90 GB, and `explorer-build` needs 20 GB more for its temporary files.

`rebuild --workers` sets how many extracts are read at a time. On 16 GB, use 4: the largest extract, Italy, is
4.5 times the size of Denmark.

## What places talk about

Two PCA maps on the card: the relevant sentences (multilingual, `embeddings`) and the relevant sentences in
English, original and translated (`embeddings` plus `embeddings_en`). `pampa_corpus.pca` builds them on
Grid'5000 (`pca-*` commands). `pca-propose --release <tag or commit>` adds them to the card of that release.
`pampa_corpus.publish.themes` holds the maths and the maps.

Vectors: `microsoft/harrier-oss-v1-0.6b` in bf16, the instruction
`Identify the land use or land cover described`, L2-normalised and stored as float16.
Maps use the Equal Earth projection (`pampa_corpus.publish.geo`) and a single H3 resolution, 5 (about 250 km²);
the explorer opens at resolution 4 (`pampa_corpus.explorer.RESOLUTION`).
Each text counts once, in its own cell, and each cell takes the mean embedding of its texts; cells with fewer
than 20 sentences are dropped and PCA is fitted on the rest. The two passes over the shards (cells, cell means)
load the next shards in the background. The card shows the PCA only: its maps and each component's share of
variance, with no axis names or axis reports.

## English translations

`pampa_corpus.translate` fills four columns of the rows a pull request adds to `data/` (`text_en`, `translation`,
`translation_language`, `translation_flags`) without changing any other column,
with [`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B) and the settings of the benchmark
that chose it ([`benchmarks/translation/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/main/benchmarks/translation), code in
[`provenance/code/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code): greedy,
float16, output budget 3× the source tokens in [32, 2048] capped at 1,020 decoder positions, its failure checks, GlotLID v3).
The budget and the checks are kept in `translate/checks.py`, unchanged from the benchmark.
Everything runs on Grid'5000; working files live in a private Hub bucket.

```
pull request ──translate-plan──▶ bucket work/<unit>/<n>.parquet   distinct (language, text) to translate
   (CPU job)                     bucket routes/<unit>.parquet       website rows GlotLID reassigns
                                 bucket plan/<unit>.json            counts
             ──translate-work──▶ bucket results/<unit>/<n>.parquet  one GPU job per free GPU (launcher),
   (GPU jobs)                                                       work shards deleted once translated
             ──translate-fill──▶ the data files with those rows, in one commit to the pull request
   (CPU job)
```

A unit is one language folder (all sources) or `unlabelled`. Routing (`translate.route`): English rows keep
their text; `website` sentences take GlotLID's label when it is another language with probability ≥ 0.9
(pages are labelled as a whole); Chinese is split into Simplified and Traditional by distinctive characters;
`fas_Arab`, `ekk_Latn`, `yue_Hani` map to NLLB's codes; Serbian Latin is transliterated to Cyrillic;
languages NLLB lacks are `unsupported`, unsplit texts `unsplit`. Each distinct text is translated once, keyed
by `sha256(code, text)[:16]`. The fill routes rows again with the same code and the recorded overrides.

```bash
# on a Grid'5000 frontend, once; every job is a CPU or GPU job in the abaca queue, logging to
# ~/pampa-logs/PAMPA-Corpus/<job id>.{out,err} (the home cleanup prunes logs older than 30 days)
mkdir -p ~/pampa-logs/PAMPA-Corpus && cd ~
oarsub -q abaca -n pampa-convert -p "gpu_count=0 AND memnode>=98304" -l nodes=1,walltime=1:30 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err \
  "bash <repo>/scripts/g5k/convert_model.sh"
oarsub -q abaca -n pampa-plan -p "gpu_count=0" -l nodes=1,walltime=6:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "PR=<n> bash <repo>/scripts/g5k/plan_job.sh"
# GPU jobs on every site until no work shard is left (the launcher of packages/common)
bash ~/pampa-repo/packages/common/scripts/dispatch_job.sh start <repo>/configs/translate.toml
# then
oarsub -q abaca -n pampa-fill -p "gpu_count=0" -l nodes=1,walltime=4:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err "PR=<n> bash <repo>/scripts/g5k/translate_fill_job.sh"
```

`<repo>` is the path of this package on the Grid'5000 site (`~/pampa-src`, a link into the clone
`~/pampa-repo` that `scripts/g5k/site_setup.sh` makes). The launcher and its settings
(`configs/translate.toml`, `configs/embed.toml`) are described in
[pampa-common's docs](https://noeflandre.github.io/PAMPA/common/dispatch/).

## Explorer Space

The [Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer) shows the sentences
LFM2.5 labelled relevant. `pampa-corpus explorer-build --release <tag or commit>` reads one release and writes the
Space's data: the map cells (every relevant sentence), a sample of about 1.5 million with at most the same number
per place and source, its FAISS index (vectors compressed to 128 bytes), the per-place mean vectors behind the PCA
layer (64 principal axes, computed on the spot for any filter) and a manifest with the release's revision and the
query model. [What a rebuild needs](#what-a-rebuild-needs) gives its memory and disk.

`scripts/g5k/explorer_job.sh <tag or commit>` builds and publishes on Grid'5000. `pampa-corpus
explorer-publish --data <out>` opens two pull requests: the data in the `explorer/` folder of the dataset,
and the app in `space/` on the Space. Merge the data first, because the app reads it.
Without `--data`, only the app goes. `make check` in `space/` runs ruff, ty, pytest at 100% coverage and keeps
`requirements.txt` in step with `pyproject.toml`.

## Files and row groups

The dataset's folders are written as `train-NNNNN-of-MMMMM.parquet` files, in row groups a reader holds one at a
time. The one-off that resharded the published `labels/` raw outputs (v5.1) is at
[`2a587a1`](https://github.com/NoeFlandre/PAMPA/blob/2a587a1e8cbceaaabb4ee69fdb6c78a9ff570fca/packages/corpus/src/pampa_corpus/reshard.py).

Vector files are written in row groups of 20,000 rows (about 32 MB) by `embedding.py` itself.

## Rewrite the shapes as MultiPolygons

`polygons/shapes` declares one geometry type in its GeoParquet footer, `"geometry_types": ["MultiPolygon"]`, so
readers that dispatch on the type (GeoPandas, DuckDB spatial, QGIS) get a single layer type. The writer
(`build.write.write_stream` with `geometry=`) turns each Polygon into a one-part MultiPolygon, refuses any other
type and writes row groups of 10,000 rows with a page index, which keeps every group far below the Hub
viewer's 300 MB. The CRS is left implicit: in GeoParquet that means `OGC:CRS84`, longitude then latitude on
WGS 84. The one-off that rewrote the shapes published before that rule (issue #397) is at
[`2a587a1`](https://github.com/NoeFlandre/PAMPA/blob/2a587a1e8cbceaaabb4ee69fdb6c78a9ff570fca/packages/corpus/src/pampa_corpus/multipolygons.py).

## Map the raw OpenStreetMap input

The polygons come from the 386 Geofabrik extracts kept as
[`osm-geofabrik-raw-pbf-extracts`](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts)
(tag `v1.0`). Geofabrik serves only current extracts, so `pampa-corpus geofabrik-fetch --out <dir>` is how to get
these inputs again: it downloads the snapshot (or the `--region` extracts) and checks each file's SHA-256 against
the dataset's `extracts.csv`. `pampa-corpus geofabrik-index` rebuilds that index from the fetched files and the
manifests of Corpus v4.0.2: each extract's region, OSM data timestamp, replication sequence and bounding box from its
header (`osmium fileinfo`), its size and SHA-256 (which must match its manifest), and its polygon count (the
manifest's `emitted_features`). On real extracts it gives the published rows byte for byte.

```bash
hf download NoeFlandre/PAMPA-Corpus --repo-type dataset --revision v4.0.2 --include "sources/description/manifests/*" --local-dir corpus
pampa-corpus geofabrik-index --pbf pbf/ --manifests corpus/sources/description/manifests/ --out extracts.csv
```

`pampa-corpus geofabrik-count` runs `osmium export` on a share of them, with the polygon selection of
the Corpus extraction (`src/pampa_corpus/osmium-export.json`), and writes each polygon's OSM type, id and H3 cell
(resolution 5, as in the Corpus maps, from its centroid) to one Parquet file per extract. `pampa-corpus geofabrik-map` counts each OSM
object once, even when it is in several extracts, and draws polygons per cell in the style of the card's maps.
The map is `assets/polygons_map.png` of that dataset. Spread the counting over sites (each job runs `WORKERS`
shares side by side), gather the cells on one site, then draw:

```bash
oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=4:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err \
  "FIRST=0 WORKERS=16 SHARDS=64 bash <repo>/scripts/g5k/geofabrik_count_job.sh"
rsync -a <other site>:geofabrik-cells/ ~/geofabrik-cells/
oarsub -q abaca -p "gpu_count=0" -l host=1,walltime=1:00 -O pampa-logs/PAMPA-Corpus/%jobid%.out -E pampa-logs/PAMPA-Corpus/%jobid%.err \
  "bash <repo>/scripts/g5k/geofabrik_map_job.sh"
```

The upstream datasets kept only some of those polygons. `pampa-corpus extract --source {description,website,wiki}
<extract>.osm.pbf <out>.parquet` applies one source's selection (`src/pampa_corpus/extract.py`, each rule pointing to
the function it reproduces in the bundles under `provenance/code/` at Corpus tag v4.0.2) to the same `osmium export`, and writes the
kept polygons' OSM type, id, name, tags (JSON) and geometry (WKB). On Albania it gives the published
description and wiki polygons exactly, and the website polygons plus one way that upstream's pyosmium handler
dropped (see the module's notes).

```bash
pampa-corpus geofabrik-fetch --out pbf/ --region albania-latest
pampa-corpus extract --source website pbf/albania-latest.osm.pbf website/albania-latest.parquet
```

## Draw the relevance benchmark's Pareto frontier

`benchmarks/relevance/plots/pareto.png` plots each checkpoint's balanced accuracy, averaged over the 85
languages of the benchmark, against its total parameters. `pampa-corpus relevance-pareto` reads `runs.parquet`
from the Hub and writes the PNG (`src/pampa_corpus/publish/pareto.py`). A size is every parameter the
checkpoint stores, as the Hub counts them, kept in `src/pampa_corpus/publish/assets/relevance_models.csv`. Runtime variants
(`@sglang`, `+DSpark`) repeat a checkpoint and have no point.

```bash
pampa-corpus relevance-pareto --out pareto.png  # a few seconds, no GPU
```

## The relevance benchmark's README

`benchmarks/relevance/` holds four typed Parquet tables, one per level: `items.parquet`, `runs.parquet` (one
row per run), `scores.parquet` (one per run and language) and `predictions.parquet` (one per run and item).
Up to v5.2 it also kept 18 report files with JSON text columns. A one-off command folded them into these
tables and checked that no value was lost ([#524](https://github.com/NoeFlandre/PAMPA/issues/524)), and was
removed once the fold reached the Hub. Its README is written from `runs.parquet`
(`src/pampa_corpus/relevance_benchmark/`):

```bash
hf download NoeFlandre/PAMPA-Corpus --repo-type dataset --include "benchmarks/relevance/runs.parquet" --local-dir hub
pampa-corpus relevance-card hub/benchmarks/relevance  # a second, no GPU
```

## Rerun the translation benchmark

The `benchmark-*` commands (`pampa_corpus.translation_benchmark.jobs`) made `benchmarks/translation/` again for v5.2:
plan what each model has to translate, translate (GPU), score with COMET-22 and MetricX-24 (GPU), then join the rows
and open a pull request. Each step has its job script, `scripts/g5k/benchmark_plan_job.sh` and the ones beside it.

## Check a labelling setup

The `label-*` commands (`pampa_corpus.label.jobs`) label a sample of the corpus again and compare it with the published
labels, through a private bucket. They write nothing to the dataset. Run them (`scripts/g5k/label_plan_job.sh` and the
ones beside it) before a labelling run on a new image.

<!-- allowed names: pampa-corpus run, repair-assemble, repair_release.py -->
