<!-- Written by "make commands" from the code. Do not edit. -->
# Commands

Build and publish the PAMPA Corpus, one step per command.

**Usage**:

```console
$ pampa-corpus [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--details`: Show the full details of an error. Goes before the command.
* `--help`: Show this message and exit.

**Commands**:

* `translate-plan`: Route the untranslated rows of a pull...
* `translate-fill`: Fill the translations of the pull...
* `translate-recheck`: Check every NLLB translation&#x27;s language...
* `translate-pending`: Work items for the launcher...
* `translate-work`: Translate work shards on this node&#x27;s GPU...
* `translate-upload-model`: Upload NLLB converted for CTranslate2 to...
* `embed-plan`: Queue the relevant texts with no vector...
* `embed-pending`: Work items for the launcher...
* `embed-work`: Embed work shards on this node&#x27;s GPU until...
* `embed-fill`: Commit each vector folder of the pull...
* `pca-compute`: PCA of the pull request&#x27;s relevant...
* `pca-propose`: The card with the two maps, and a pull...
* `card-render`: Render the card of a release&#x27;s pull...
* `relevance-pareto`: Draw the relevance benchmark&#x27;s Pareto...
* `relevance-card`: Write the relevance benchmark&#x27;s README...
* `benchmark-plan`: Check the test sets against the published...
* `benchmark-translate`: Translate one model&#x27;s work shards on the...
* `benchmark-fetch`: Download shards of the benchmark&#x27;s bucket...
* `benchmark-put`: Upload the shards under FOLDER to the...
* `benchmark-assemble`: Join kept and new rows, write the card and...
* `label-plan`: Sample corpus rows and upload their...
* `label-work`: Label the sampled texts on this node&#x27;s GPU...
* `label-report`: Compare the sampled rows&#x27; decisions with...
* `label-remove`: Delete the labelling check&#x27;s bucket.
* `gpu-check-plan`: Queue published sentences to translate and...
* `gpu-check-report`: Compare the new translations and vectors...
* `gpu-check-clear`: Delete what the check put in the buckets...
* `repair-open`: Open the pull request the repair shards...
* `repair-shard`: Label one shard of LFM2.5&#x27;s failed texts...
* `repair-benchmark`: Score each mode on the benchmark&#x27;s labels...
* `leftovers-plan`: Make v4.0&#x27;s new rows, edits and texts to...
* `leftovers-shard`: Label one shard of the staged texts in one...
* `repair-residual`: Label again what no shard decided, in each...
* `explorer-build`: Download a release and write the explorer...
* `explorer-publish`: Open a pull request with the explorer&#x27;s...
* `geofabrik-fetch`: Download the Geofabrik extracts the Corpus...
* `geofabrik-index`: Write the extracts dataset&#x27;s index: each...
* `geofabrik-count`: Write the H3 cell of every polygon of a...
* `geofabrik-map`: Count the polygons of every Geofabrik...
* `extract`: Write the polygons of an extract that one...
* `text-lengths`: Length of each source&#x27;s text at the...
* `rebuild`: Build v5.0&#x27;s data/ and polygons/shapes/...
* `rebuild-check`: Rebuild a region, or the whole Corpus,...
* `crosscheck`: Check that a release&#x27;s tables agree with...

## `pampa-corpus translate-plan`

Route the untranslated rows of a pull request, upload the texts to translate (CPU job).

**Usage**:

```console
$ pampa-corpus translate-plan [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-plan]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 8]
* `--unit <list[str]>`: Plan only this unit (repeatable).
* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--help`: Show this message and exit.

## `pampa-corpus translate-fill`

Fill the translations of the pull request&#x27;s untranslated rows and commit their files (CPU job).

**Usage**:

```console
$ pampa-corpus translate-fill [OPTIONS]
```

**Options**:

* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-out]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-assemble]
* `--help`: Show this message and exit.

## `pampa-corpus translate-recheck`

Check every NLLB translation&#x27;s language again with GlotLID v3 and commit changes to a PR (CPU job).

**Usage**:

```console
$ pampa-corpus translate-recheck [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-recheck]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 8]
* `--help`: Show this message and exit.

## `pampa-corpus translate-pending`

Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket.

**Usage**:

```console
$ pampa-corpus translate-pending [OPTIONS]
```

**Options**:

* `--try-again`: First forget the shards given up.
* `--help`: Show this message and exit.

## `pampa-corpus translate-work`

Translate work shards on this node&#x27;s GPU until the time budget runs out (GPU job).

**Usage**:

```console
$ pampa-corpus translate-work [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-translate]
* `--offset <int>`: Where in the shard list this job starts.  [default: 0]
* `--minutes <float>`: Time budget: no shard starts that may not end in it.  [default: 50]
* `--help`: Show this message and exit.

## `pampa-corpus translate-upload-model`

Upload NLLB converted for CTranslate2 to the bucket (``scripts/g5k/convert_model.sh``).

**Usage**:

```console
$ pampa-corpus translate-upload-model [OPTIONS] {folder}
```

**Arguments**:

* `folder <path>`: [required]

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus embed-plan`

Queue the relevant texts with no vector and record the vectors no text needs (CPU job).

**Usage**:

```console
$ pampa-corpus embed-plan [OPTIONS]
```

**Options**:

* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-embed-plan]
* `--folder <list[embeddings|embeddings_en]>`: A vector folder to work on (repeat for several, default: both).
* `--help`: Show this message and exit.

## `pampa-corpus embed-pending`

Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket.

**Usage**:

```console
$ pampa-corpus embed-pending [OPTIONS]
```

**Options**:

* `--try-again`: First forget the shards given up.
* `--help`: Show this message and exit.

## `pampa-corpus embed-work`

Embed work shards on this node&#x27;s GPU until the time budget runs out (GPU job).

**Usage**:

```console
$ pampa-corpus embed-work [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-embed]
* `--offset <int>`: Where in the shard list this job starts.  [default: 0]
* `--minutes <float>`: Time budget: no shard starts that may not end in it.  [default: 50]
* `--help`: Show this message and exit.

## `pampa-corpus embed-fill`

Commit each vector folder of the pull request with its new vectors in, its orphans out (CPU job).

**Usage**:

```console
$ pampa-corpus embed-fill [OPTIONS]
```

**Options**:

* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-embed-fill]
* `--folder <list[embeddings|embeddings_en]>`: A vector folder to work on (repeat for several, default: both).
* `--help`: Show this message and exit.

## `pampa-corpus pca-compute`

PCA of the pull request&#x27;s relevant sentences, multilingual and English (CPU job).

English covers the original and the translated sentences. The outputs go to the bucket.

**Usage**:

```console
$ pampa-corpus pca-compute [OPTIONS]
```

**Options**:

* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-pca]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-pca-work]
* `--help`: Show this message and exit.

## `pampa-corpus pca-propose`

The card with the two maps, and a pull request with only the figures and the card (CPU job).

**Usage**:

```console
$ pampa-corpus pca-propose [OPTIONS]
```

**Options**:

* `--release <str>`: Tag or commit of the corpus release to add the maps to.  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-pca-out]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-pca-work]
* `--help`: Show this message and exit.

## `pampa-corpus card-render`

Render the card of a release&#x27;s pull request, with the two maps, and commit it there (CPU job).

**Usage**:

```console
$ pampa-corpus card-render [OPTIONS]
```

**Options**:

* `--pr <int>`: The dataset pull request of the next release (its rows to fill).  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-card-out]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-card-work]
* `--help`: Show this message and exit.

## `pampa-corpus relevance-pareto`

Draw the relevance benchmark&#x27;s Pareto frontier from its results on the Hub (laptop-size job).

**Usage**:

```console
$ pampa-corpus relevance-pareto [OPTIONS]
```

**Options**:

* `--out <path>`: The PNG to write.  [default: benchmarks/relevance/plots/pareto.png]
* `--help`: Show this message and exit.

## `pampa-corpus relevance-card`

Write the relevance benchmark&#x27;s README from its runs.parquet.

**Usage**:

```console
$ pampa-corpus relevance-card [OPTIONS] {folder}
```

**Arguments**:

* `folder <path>`: The benchmark folder, with its runs.parquet.  [required]

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus benchmark-plan`

Check the test sets against the published segments and plan every model&#x27;s reruns (CPU job).

**Usage**:

```console
$ pampa-corpus benchmark-plan [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-benchmark]
* `--help`: Show this message and exit.

## `pampa-corpus benchmark-translate`

Translate one model&#x27;s work shards on the GPU until none is left or time runs out.

**Usage**:

```console
$ pampa-corpus benchmark-translate [OPTIONS]
```

**Options**:

* `--model <str>`: A model of the translation benchmark (its folder name).  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-benchmark]
* `--offset <int>`: Where in the work list to start (the job id).  [default: 0]
* `--minutes <float>`: Time budget.  [default: 50]
* `--nllb <path>`: NLLB converted for CTranslate2.
* `--help`: Show this message and exit.

## `pampa-corpus benchmark-fetch`

Download shards of the benchmark&#x27;s bucket into DEST, one path per line.

**Usage**:

```console
$ pampa-corpus benchmark-fetch [OPTIONS] {prefix} {dest}
```

**Arguments**:

* `prefix <str>`: results (those not yet scored) or scored.  [required]
* `dest <path>`: [required]

**Options**:

* `--model <list[str]>`: Only this model&#x27;s shards (repeat for several).
* `--help`: Show this message and exit.

## `pampa-corpus benchmark-put`

Upload the shards under FOLDER to the benchmark&#x27;s bucket, at the same relative paths.

**Usage**:

```console
$ pampa-corpus benchmark-put [OPTIONS] {folder} {prefix}
```

**Arguments**:

* `folder <path>`: [required]
* `prefix <str>`: Where in the bucket.  [required]

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus benchmark-assemble`

Join kept and new rows, write the card and figure, and propose them to the PAMPA Corpus (CPU job).

**Usage**:

```console
$ pampa-corpus benchmark-assemble [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-benchmark]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-benchmark-out]
* `--help`: Show this message and exit.

## `pampa-corpus label-plan`

Sample corpus rows and upload their tokenized prompts to the bucket (CPU job).

**Usage**:

```console
$ pampa-corpus label-plan [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of one labelling check.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-label]
* `--sample <int>`: Rows to label: half relevant, half not.  [default: 48]
* `--seed <int>`: Sampling seed.  [default: 0]
* `--help`: Show this message and exit.

## `pampa-corpus label-work`

Label the sampled texts on this node&#x27;s GPU and upload the generations (GPU job).

**Usage**:

```console
$ pampa-corpus label-work [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of one labelling check.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-label]
* `--help`: Show this message and exit.

## `pampa-corpus label-report`

Compare the sampled rows&#x27; decisions with their existing labels.

**Usage**:

```console
$ pampa-corpus label-report [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of one labelling check.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-label]
* `--at-least <float>`: The share of rows that must keep their label, or exit with status 1.
* `--help`: Show this message and exit.

## `pampa-corpus label-remove`

Delete the labelling check&#x27;s bucket.

**Usage**:

```console
$ pampa-corpus label-remove [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of one labelling check.  [required]
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-plan`

Queue published sentences to translate and embed again, in the buckets of both jobs (CPU job).

**Usage**:

```console
$ pampa-corpus gpu-check-plan [OPTIONS]
```

**Options**:

* `--release <str>`: The published version to compare with, a tag or a commit.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-gpu-check]
* `--sentences <int>`: Sentences to translate, and texts to embed.  [default: 2000]
* `--seed <int>`: Sampling seed.  [default: 0]
* `--broken`: Add a shard that crashes its jobs.
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-report`

Compare the new translations and vectors with the published ones; exit 1 if they differ too much.

**Usage**:

```console
$ pampa-corpus gpu-check-report [OPTIONS]
```

**Options**:

* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-gpu-check]
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-clear`

Delete what the check put in the buckets of both jobs, and only that.

**Usage**:

```console
$ pampa-corpus gpu-check-clear [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus repair-open`

Open the pull request the repair shards stage their results in, and print its number.

**Usage**:

```console
$ pampa-corpus repair-open [OPTIONS]
```

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus repair-shard`

Label one shard of LFM2.5&#x27;s failed texts in one round on this node&#x27;s GPU, and stage it (GPU job).

**Usage**:

```console
$ pampa-corpus repair-shard [OPTIONS]
```

**Options**:

* `--pr <int>`: The staging pull request (repair-open).  [required]
* `--index <int>`: This shard.  [required]
* `--count <int>`: Shards in all.  [required]
* `--round <str>`: The round to run: gemma4 or lfm25.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-repair]
* `--help`: Show this message and exit.

## `pampa-corpus repair-benchmark`

Score each mode on the benchmark&#x27;s labels before any repair run, and time it (GPU job).

**Usage**:

```console
$ pampa-corpus repair-benchmark [OPTIONS]
```

**Options**:

* `--mode <list[str]>`: lfm25, gemma4 or gemma4-direct.  [required]
* `--cut-only / --no-cut-only`: Only the items LFM2.5&#x27;s benchmark run cut off.  [default: no-cut-only]
* `--limit <int>`: Only the first items by hash (speed canary).
* `--max-running-requests <int>`: Requests at once (speed canary), 0 for SGLang&#x27;s own.  [default: 64]
* `--draft / --no-draft`: Gemma&#x27;s multi-token-prediction draft (speed canary).  [default: no-draft]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-repair-benchmark]
* `--help`: Show this message and exit.

## `pampa-corpus leftovers-plan`

Make v4.0&#x27;s new rows, edits and texts to label from the release, and stage them (GPU job).

**Usage**:

```console
$ pampa-corpus leftovers-plan [OPTIONS]
```

**Options**:

* `--pr <int>`: The staging pull request (repair-open).  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-leftovers]
* `--help`: Show this message and exit.

## `pampa-corpus leftovers-shard`

Label one shard of the staged texts in one round on this node&#x27;s GPU, and stage it (GPU job).

**Usage**:

```console
$ pampa-corpus leftovers-shard [OPTIONS]
```

**Options**:

* `--pr <int>`: The staging pull request (repair-open).  [required]
* `--index <int>`: This shard.  [required]
* `--count <int>`: Shards in all.  [required]
* `--round <str>`: The round to run: gemma4 or lfm25.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-leftovers]
* `--help`: Show this message and exit.

## `pampa-corpus repair-residual`

Label again what no shard decided, in each round given, and stage it (GPU job after the shards).

**Usage**:

```console
$ pampa-corpus repair-residual [OPTIONS]
```

**Options**:

* `--pr <int>`: The staging pull request (repair-open).  [required]
* `--round <list[str]>`: A round to finish (gemma4, lfm25).  [required]
* `--index <int>`: This shard.  [default: 0]
* `--count <int>`: Shards in all.  [default: 1]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-repair-residual]
* `--help`: Show this message and exit.

## `pampa-corpus explorer-build`

Download a release and write the explorer Space&#x27;s data: cells, sample, index, manifest (CPU job).

**Usage**:

```console
$ pampa-corpus explorer-build [OPTIONS]
```

**Options**:

* `--release <str>`: Tag or commit of the corpus release to explore.  [required]
* `--scratch <path>`: Node-local scratch directory.  [default: /tmp/pampa-explorer]
* `--out <path>`: Directory holding the publishable dataset.  [default: space/data]
* `--target <int>`: Sentences in the sample.  [default: 1500000]
* `--help`: Show this message and exit.

## `pampa-corpus explorer-publish`

Open a pull request with the explorer&#x27;s data, if given, on its dataset, and one with the app.

Prints their URLs. Merge the data first: the app reads it from the dataset.

**Usage**:

```console
$ pampa-corpus explorer-publish [OPTIONS]
```

**Options**:

* `--data <path>`: The data written by explorer-build. Without it, only the app goes.
* `--app <path>`: The Space&#x27;s code.  [default: space]
* `--help`: Show this message and exit.

## `pampa-corpus geofabrik-fetch`

Download the Geofabrik extracts the Corpus was built from, each checked against its SHA-256.

**Usage**:

```console
$ pampa-corpus geofabrik-fetch [OPTIONS]
```

**Options**:

* `--out <path>`: Directory to download into.  [required]
* `--region <list[str]>`: Geofabrik stems (default: all).
* `--help`: Show this message and exit.

## `pampa-corpus geofabrik-index`

Write the extracts dataset&#x27;s index: each extract&#x27;s header, size, SHA-256, polygons (needs osmium).

**Usage**:

```console
$ pampa-corpus geofabrik-index [OPTIONS]
```

**Options**:

* `--pbf <path>`: The directory geofabrik-fetch wrote.  [required]
* `--manifests <path>`: The Corpus&#x27;s sources/description/manifests/ directory, at tag v4.0.2.  [required]
* `--out <path>`: The CSV to write.  [default: extracts.csv]
* `--help`: Show this message and exit.

## `pampa-corpus geofabrik-count`

Write the H3 cell of every polygon of a share of the Geofabrik extracts (CPU job, needs osmium).

**Usage**:

```console
$ pampa-corpus geofabrik-count [OPTIONS]
```

**Options**:

* `--out <path>`: Directory of the per-extract cell files.  [required]
* `--shard <int>`: This job&#x27;s share of the extracts, from 0.  [default: 0]
* `--shards <int>`: Number of shares.  [default: 1]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-geofabrik]
* `--help`: Show this message and exit.

## `pampa-corpus geofabrik-map`

Count the polygons of every Geofabrik extract per H3 cell, each OSM object once, and draw them.

**Usage**:

```console
$ pampa-corpus geofabrik-map [OPTIONS]
```

**Options**:

* `--cells <path>`: The directory geofabrik-count wrote.  [required]
* `--out <path>`: The PNG to write.  [default: polygons_map.png]
* `--counts <path>`: The Parquet file of the polygons per cell to write.  [default: polygons_per_cell.parquet]
* `--expect <int>`: Stop unless there are this many polygons.
* `--publish / --no-publish`: Open a pull request with both on the extracts.  [default: no-publish]
* `--help`: Show this message and exit.

## `pampa-corpus extract`

Write the polygons of an extract that one upstream dataset kept (needs osmium).

**Usage**:

```console
$ pampa-corpus extract [OPTIONS] {pbf} {out}
```

**Arguments**:

* `pbf <path>`: A Geofabrik extract (.osm.pbf).  [required]
* `out <path>`: The Parquet file of the kept polygons.  [required]

**Options**:

* `--source <description|website|wiki>`: The upstream dataset whose selection to apply.  [required]
* `--help`: Show this message and exit.

## `pampa-corpus text-lengths`

Length of each source&#x27;s text at the language-identification stage, from texts/.

**Usage**:

```console
$ pampa-corpus text-lengths [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag, commit or refs/pr/N of the Corpus whose texts/ to read.  [required]
* `--out <path>`: The JSON file to write.  [default: text-lengths.json]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-text-lengths]
* `--help`: Show this message and exit.

## `pampa-corpus rebuild`

Build v5.0&#x27;s data/ and polygons/shapes/ from the Geofabrik extracts and texts/, in the pull request.

**Usage**:

```console
$ pampa-corpus rebuild [OPTIONS]
```

**Options**:

* `--pr <int>`: The v5.0 pull request holding texts/ (31).  [required]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-rebuild]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 8]
* `--help`: Show this message and exit.

## `pampa-corpus rebuild-check`

Rebuild a region, or the whole Corpus, from its raw inputs and compare it with a release. No upload.

**Usage**:

```console
$ pampa-corpus rebuild-check [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag, commit or refs/pr/N of the dataset to compare with.  [required]
* `--region <list[str]>`: Rebuild only this region, such as andorra (repeatable).
* `--neighbour <list[str]>`: A region whose extract overlaps it, read too (repeatable).
* `--carried <int>`: Texts known to have no polygon in the extracts (80 in the whole Corpus).  [default: 0]
* `--work <path>`: Scratch directory for staged data.  [default: /tmp/pampa-rebuild-check]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 4]
* `--help`: Show this message and exit.

## `pampa-corpus crosscheck`

Check that a release&#x27;s tables agree with each other and with its card (16 GB of memory).

**Usage**:

```console
$ pampa-corpus crosscheck [OPTIONS]
```

**Options**:

* `--folder <path>`: Where to download the release, or where it already is.  [required]
* `--revision <str>`: Tag, commit or refs/pr/N of the dataset.  [default: main]
* `--embeddings`: Check the vectors too (44 GB).
* `--help`: Show this message and exit.

