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
* `label-new-plan`: Queue the texts of a pull request that a...
* `label-new-pending`: Work items for the launcher...
* `label-new-work`: Label work shards on this node&#x27;s GPU until...
* `label-new-fill`: Commit the labels of the new sentences to...
* `split-new-plan`: Queue the texts that a pull request has in...
* `split-new-pending`: Work items for the launcher...
* `split-new-work`: Split work shards on this node&#x27;s GPU until...
* `split-new-fill`: Commit the new sentences to data/ in the...
* `gpu-check-plan`: Queue published sentences to translate and...
* `gpu-check-report`: Compare the new translations and vectors...
* `gpu-check-clear`: Delete what the check put in the buckets...
* `repair-benchmark`: Score each mode on the benchmark&#x27;s labels,...
* `explorer-build`: Download a release and write the explorer...
* `explorer-publish`: Open a pull request with the explorer&#x27;s...
* `geofabrik-fetch`: Download the Geofabrik extracts the Corpus...
* `geofabrik-index`: Write the extracts dataset&#x27;s index: each...
* `geofabrik-count`: Write the H3 cell of every polygon of a...
* `geofabrik-map`: Count the polygons of every Geofabrik...
* `extract`: Write the polygons of an extract that one...
* `extract-compare`: Count the polygons that the shared rule...
* `gained-scan`: List the places that the shared rule adds...
* `gained-list`: List the pages and articles that the new...
* `gained-read`: Read the pages and articles of the new...
* `gained-texts`: Write what was read as the tables of...
* `text-lengths`: Length of each source&#x27;s text at the...
* `rebuild`: Build data/, polygons/ and texts/osm/ from...
* `rebuild-check`: Rebuild a region, or the whole Corpus,...
* `grow`: Read the web pages and articles of a...
* `read-lost`: Read the pages of all regions that a...
* `grow-check`: Split the stored texts of a region again,...
* `check-translations`: Flag the translations of data/ that change...
* `label-columns`: Write each model&#x27;s label beside every...
* `text-issues`: Say beside every sentence of data/ why it...
* `crosscheck`: Check that a release&#x27;s tables agree with...

## `pampa-corpus translate-plan`

Route the untranslated rows of a pull request, upload the texts to translate (CPU job).

**Usage**:

```console
$ pampa-corpus translate-plan [OPTIONS]
```

**Options**:

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-plan]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 8]
* `--unit <list[str]>`: Plan only this unit (repeatable).
* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--help`: Show this message and exit.

## `pampa-corpus translate-fill`

Fill the translations of the pull request&#x27;s untranslated rows and commit their files (CPU job).

**Usage**:

```console
$ pampa-corpus translate-fill [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-out]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-assemble]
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

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-translate]
* `--offset <int>`: Where in the shard list this job starts.  [default: 0]
* `--budget-minutes <float>`: Time budget: no shard starts that may not end within these minutes.  [default: 50]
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

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-embed-plan]
* `--vectors <list[embeddings|embeddings_en]>`: A vector folder to work on (repeat for several, default: both).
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

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-embed]
* `--offset <int>`: Where in the shard list this job starts.  [default: 0]
* `--budget-minutes <float>`: Time budget: no shard starts that may not end within these minutes.  [default: 50]
* `--dtype <str>`: float16 on a GPU without bfloat16: the model then runs in float32.  [env var: DTYPE]
* `--bucket <str>`: Private bucket of the embedding jobs, another one for a check.  [env var: EMBED_BUCKET; default: NoeFlandre/georeset-embeddings]
* `--help`: Show this message and exit.

## `pampa-corpus embed-fill`

Commit each vector folder of the pull request with its new vectors in, its orphans out (CPU job).

**Usage**:

```console
$ pampa-corpus embed-fill [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-embed-fill]
* `--vectors <list[embeddings|embeddings_en]>`: A vector folder to work on (repeat for several, default: both).
* `--help`: Show this message and exit.

## `pampa-corpus pca-compute`

PCA of the pull request&#x27;s relevant sentences, multilingual and English (CPU job).

English covers the original and the translated sentences. The outputs go to the bucket.

**Usage**:

```console
$ pampa-corpus pca-compute [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-pca-work]
* `--help`: Show this message and exit.

## `pampa-corpus pca-propose`

The card with the two maps, and a pull request with only the figures and the card (CPU job).

**Usage**:

```console
$ pampa-corpus pca-propose [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag or commit of the corpus release to add the maps to.  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-pca-out]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-pca-work]
* `--help`: Show this message and exit.

## `pampa-corpus card-render`

Render the card of a release&#x27;s pull request, with the two maps, and commit it there (CPU job).

**Usage**:

```console
$ pampa-corpus card-render [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--out <path>`: Directory holding the publishable dataset.  [default: /tmp/pampa-card-out]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-card-work]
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

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-benchmark]
* `--help`: Show this message and exit.

## `pampa-corpus benchmark-translate`

Translate one model&#x27;s work shards on the GPU until none is left or time runs out.

**Usage**:

```console
$ pampa-corpus benchmark-translate [OPTIONS]
```

**Options**:

* `--model <str>`: A model of the translation benchmark (its folder name).  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-benchmark]
* `--offset <int>`: Where in the work list to start (the job id).  [default: 0]
* `--budget-minutes <float>`: Time budget: no shard starts that may not end within these minutes.  [default: 50]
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

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-benchmark]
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
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label]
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
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label]
* `--help`: Show this message and exit.

## `pampa-corpus label-report`

Compare the sampled rows&#x27; decisions with their existing labels.

**Usage**:

```console
$ pampa-corpus label-report [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of one labelling check.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label]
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

## `pampa-corpus label-new-plan`

Queue the texts of a pull request that a model has not labelled yet (CPU job).

**Usage**:

```console
$ pampa-corpus label-new-plan [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label-new]
* `--help`: Show this message and exit.

## `pampa-corpus label-new-pending`

Work items for the launcher (pampa_common.dispatch): the work shards left in the bucket.

**Usage**:

```console
$ pampa-corpus label-new-pending [OPTIONS]
```

**Options**:

* `--try-again`: First forget the shards given up.
* `--help`: Show this message and exit.

## `pampa-corpus label-new-work`

Label work shards on this node&#x27;s GPU until the time budget runs out (GPU job).

**Usage**:

```console
$ pampa-corpus label-new-work [OPTIONS]
```

**Options**:

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label-new]
* `--offset <int>`: Which model comes first, and where in its shards this job starts.  [default: 0]
* `--budget-minutes <float>`: Time budget: no shard starts that may not end within these minutes.  [default: 50]
* `--help`: Show this message and exit.

## `pampa-corpus label-new-fill`

Commit the labels of the new sentences to the pull request (CPU job).

**Usage**:

```console
$ pampa-corpus label-new-fill [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-label-new-fill]
* `--help`: Show this message and exit.

## `pampa-corpus split-new-plan`

Queue the texts that a pull request has in texts/added, to split into sentences (CPU job).

**Usage**:

```console
$ pampa-corpus split-new-plan [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-split-new]
* `--help`: Show this message and exit.

## `pampa-corpus split-new-pending`

Work items for the launcher (pampa_common.dispatch): the texts left to split.

**Usage**:

```console
$ pampa-corpus split-new-pending [OPTIONS]
```

**Options**:

* `--try-again`: First forget the shards given up.
* `--help`: Show this message and exit.

## `pampa-corpus split-new-work`

Split work shards on this node&#x27;s GPU until the time budget runs out (GPU job).

**Usage**:

```console
$ pampa-corpus split-new-work [OPTIONS]
```

**Options**:

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-split-new]
* `--offset <int>`: Where in the list of shards this job starts.  [default: 0]
* `--budget-minutes <float>`: Time budget: no shard starts that may not end within these minutes.  [default: 50]
* `--help`: Show this message and exit.

## `pampa-corpus split-new-fill`

Commit the new sentences to data/ in the pull request (CPU job).

**Usage**:

```console
$ pampa-corpus split-new-fill [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--folder <path>`: The folder gained-scan wrote.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-split-new-fill]
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-plan`

Queue published sentences to translate and embed again, in the buckets of both jobs (CPU job).

**Usage**:

```console
$ pampa-corpus gpu-check-plan [OPTIONS]
```

**Options**:

* `--revision <str>`: The published version to compare with, a tag or a commit.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-gpu-check]
* `--sample <int>`: Sentences to translate, and texts to embed.  [default: 2000]
* `--seed <int>`: Sampling seed.  [default: 0]
* `--bucket <str>`: Private bucket of the embedding jobs, another one for a check.  [env var: EMBED_BUCKET; default: NoeFlandre/georeset-embeddings]
* `--broken`: Add a shard that crashes its jobs.
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-report`

Compare the new translations and vectors with the published ones; exit 1 if they differ too much.

**Usage**:

```console
$ pampa-corpus gpu-check-report [OPTIONS]
```

**Options**:

* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-gpu-check]
* `--bucket <str>`: Private bucket of the embedding jobs, another one for a check.  [env var: EMBED_BUCKET; default: NoeFlandre/georeset-embeddings]
* `--help`: Show this message and exit.

## `pampa-corpus gpu-check-clear`

Delete what the check put in the buckets of both jobs, and only that.

**Usage**:

```console
$ pampa-corpus gpu-check-clear [OPTIONS]
```

**Options**:

* `--bucket <str>`: Private bucket of the embedding jobs, another one for a check.  [env var: EMBED_BUCKET; default: NoeFlandre/georeset-embeddings]
* `--help`: Show this message and exit.

## `pampa-corpus repair-benchmark`

Score each mode on the benchmark&#x27;s labels, and time it (GPU job).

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
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-repair-benchmark]
* `--help`: Show this message and exit.

## `pampa-corpus explorer-build`

Download a release and write the explorer Space&#x27;s data: cells, sample, index, manifest (CPU job).

**Usage**:

```console
$ pampa-corpus explorer-build [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag or commit of the corpus release to explore.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-explorer]
* `--out <path>`: Directory holding the publishable dataset.  [default: space/data]
* `--sample <int>`: Sentences in the sample.  [default: 1500000]
* `--help`: Show this message and exit.

## `pampa-corpus explorer-publish`

Open a pull request with the explorer&#x27;s data, if given, on its dataset, and one with the app.

Prints their URLs. The app reads the data at the commit DATA_REVISION of its app.py. To show new data,
merge it, set DATA_REVISION to the merged commit, then run this again without --folder.

**Usage**:

```console
$ pampa-corpus explorer-publish [OPTIONS]
```

**Options**:

* `--folder <path>`: The data written by explorer-build. Without it, only the app goes.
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
* `--part K/N`: Only the extracts whose number is K mod N.  [default: 0, 1]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-geofabrik]
* `--help`: Show this message and exit.

## `pampa-corpus geofabrik-map`

Count the polygons of every Geofabrik extract per H3 cell, each OSM object once, and draw them.

**Usage**:

```console
$ pampa-corpus geofabrik-map [OPTIONS]
```

**Options**:

* `--folder <path>`: The directory geofabrik-count wrote.  [required]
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

## `pampa-corpus extract-compare`

Count the polygons that the shared rule gains and loses in an extract, per source (needs osmium).

**Usage**:

```console
$ pampa-corpus extract-compare [OPTIONS] {pbf}
```

**Arguments**:

* `pbf <path>`: A Geofabrik extract (.osm.pbf).  [required]

**Options**:

* `--help`: Show this message and exit.

## `pampa-corpus gained-scan`

List the places that the shared rule adds in every extract, and what their tags name (needs osmium).

**Usage**:

```console
$ pampa-corpus gained-scan [OPTIONS]
```

**Options**:

* `--out <path>`: Folder of the tables of each extract.  [required]
* `--part K/N`: Only the extracts whose number is K mod N.  [default: 0, 1]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-gained]
* `--help`: Show this message and exit.

## `pampa-corpus gained-list`

List the pages and articles that the new places name and a release does not have.

**Usage**:

```console
$ pampa-corpus gained-list [OPTIONS]
```

**Options**:

* `--folder <path>`: The folder gained-scan wrote.  [required]
* `--revision <str>`: Tag, commit or refs/pr/N of the Corpus to compare with.  [required]
* `--out <path>`: Folder of the lists to write.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-gained]
* `--help`: Show this message and exit.

## `pampa-corpus gained-read`

Read the pages and articles of the new places, at the pace that Wikimedia allows. No upload.

**Usage**:

```console
$ pampa-corpus gained-read [OPTIONS]
```

**Options**:

* `--folder <path>`: The folder gained-list wrote. What is read goes beside.  [required]
* `--sample <int range>`: Read only the texts of this many places, for a trial.  [x&gt;=1]
* `--budget-minutes <float>`: Start no new file after this many minutes. One takes up to 20.  [default: 100]
* `--help`: Show this message and exit.

## `pampa-corpus gained-texts`

Write what was read as the tables of texts/added, checked against the lists. No upload.

**Usage**:

```console
$ pampa-corpus gained-texts [OPTIONS]
```

**Options**:

* `--folder <path>`: The folder gained-list wrote, once gained-read is done.  [required]
* `--out <path>`: Folder of the tables, as the Hub has them.  [required]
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
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-text-lengths]
* `--help`: Show this message and exit.

## `pampa-corpus rebuild`

Build data/, polygons/ and texts/osm/ from the extracts and texts/, in the pull request.

**Usage**:

```console
$ pampa-corpus rebuild [OPTIONS]
```

**Options**:

* `--pr N`: The dataset pull request of the next release: its number, or refs/pr/N.  [required]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-rebuild]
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
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-rebuild-check]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 4]
* `--help`: Show this message and exit.

## `pampa-corpus grow`

Read the web pages and articles of a region that a release does not have, and add them.

Nothing is uploaded without --propose.

**Usage**:

```console
$ pampa-corpus grow [OPTIONS]
```

**Options**:

* `--region <str>`: The region whose new texts are added, such as andorra.  [required]
* `--revision <str>`: Tag, commit or refs/pr/N of the dataset to add to.  [default: main]
* `--pbf <path>`: A newer extract of the region. Default: the one of the releases.
* `--lost`: Also read the pages that the release could not, or an archive&#x27;s copy.
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-grow]
* `--propose`: Open a draft pull request of the dataset with the files.
* `--help`: Show this message and exit.

## `pampa-corpus read-lost`

Read the pages of all regions that a release could not, or an archive&#x27;s copy. Days, no upload.

**Usage**:

```console
$ pampa-corpus read-lost [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag, commit or refs/pr/N of the dataset.  [default: main]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-grow]
* `--help`: Show this message and exit.

## `pampa-corpus grow-check`

Split the stored texts of a region again, add documents again, compare with a release. No upload.

**Usage**:

```console
$ pampa-corpus grow-check [OPTIONS]
```

**Options**:

* `--revision <str>`: Tag, commit or refs/pr/N of the dataset to compare with.  [required]
* `--region <str>`: The region whose texts are split again, such as andorra.  [required]
* `--at-least <float range>`: Fail when a smaller share of the sentences is the same.  [default: 0.999; 0&lt;=x&lt;=1]
* `--work <path>`: Work folder: downloads, and files that only later steps read.  [default: /tmp/pampa-grow-check]
* `--help`: Show this message and exit.

## `pampa-corpus check-translations`

Flag the translations of data/ that change a fact or are invented (16 GB of memory, 6 GB of disk).

**Usage**:

```console
$ pampa-corpus check-translations [OPTIONS]
```

**Options**:

* `--folder <path>`: A local copy of the release, with the whole of data/.  [required]
* `--workers <int>`: Parallel memory-heavy jobs.  [default: 4]
* `--help`: Show this message and exit.

## `pampa-corpus label-columns`

Write each model&#x27;s label beside every sentence of data/, from labels/ (9 GB of memory).

**Usage**:

```console
$ pampa-corpus label-columns [OPTIONS]
```

**Options**:

* `--folder <path>`: A local copy of the release, with data/ and labels/.  [required]
* `--help`: Show this message and exit.

## `pampa-corpus text-issues`

Say beside every sentence of data/ why it is probably not about its place, if a reason is known.

**Usage**:

```console
$ pampa-corpus text-issues [OPTIONS]
```

**Options**:

* `--folder <path>`: A local copy of the release, with data/ and texts/website/.  [required]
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
* `--embeddings`: Check the vectors too (54 GB).
* `--help`: Show this message and exit.

