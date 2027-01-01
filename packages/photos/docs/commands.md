<!-- Written by "make commands" from the code. Do not edit. -->
# Commands

Recover the PAMPA Photos and publish them on the Hub, one step per command.

**Usage**:

```console
$ pampa-photos [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--details`: Show the full details of an error. Goes before the command.
* `--help`: Show this message and exit.

**Commands**:

* `open-pr`: Open an empty pull request on the dataset...
* `manifest`: Every photo with a public https link.
* `landscape`: The iNaturalist landscape subset.
* `fetch`: Download the photos of one source as...
* `mapillary-fetch`: Capped fetch of the mapillary:// photos...
* `cap`: Photos above the cap of 1,000 per H3 cell,...
* `rewrite-cap`: Remove the photos above the cap from the...
* `private`: Move the images whose license does not...
* `shape`: The 360° check of the stored images:...
* `location`: Location artifacts of the stored photos...
* `polygons`: The Corpus polygons that each stored photo...
* `embed`: SigLIP2 embeddings of the stored photos...
* `landscape-embeddings`: Copy the embeddings of the landscape subset.
* `landscape-score`: Landscape score of the embedded photos:...
* `caption`: Caption worker: the shards of the site...
* `dispatch`: Keep caption workers running on Grid'5000...
* `caption-embed`: Harrier embeddings of the captions (GPU if...
* `caption-embed-queue`: Harrier embeddings of the caption shards...
* `caption-check`: A worker's captions or embeddings against...
* `caption-similarity`: Cosine of each photo's Gemma and LFM...
* `caption-agreement`: Caption similarity against random pairs:...
* `caption-counts`: The captioned photos per H3 cell, all...
* `caption-pca`: PCA maps of the caption embeddings, per...
* `index`: Status of every photo of the source table.
* `maps`: The maps of each subset (or of one with...
* `card`: The dataset card, with statistics from the...
* `verify`: File sizes and duplicate photos on the Hub...
* `crosscheck`: Whether the tables, the borders and the...
* `rebuild-check`: Make the published columns of a few photos...
* `explorer`: The sample of the explorer Space: one...
* `landscape-mosaic`: Mosaics of the landscape score bands, for...

## `pampa-photos open-pr`

Open an empty pull request on the dataset and print its name, for jobs to share with `--pr`.

**Usage**:

```console
$ pampa-photos open-pr [OPTIONS] {title}
```

**Arguments**:

* `title <str>`: what the pull request brings  [required]

**Options**:

* `--help`: Show this message and exit.

## `pampa-photos manifest`

Every photo with a public https link.

**Usage**:

```console
$ pampa-photos manifest [OPTIONS]
```

**Options**:

* `--inputs FOLDER`: the folder of the private inputs (default: none, start from the index of the published dataset)  [env var: PHOTOS_INPUTS]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--help`: Show this message and exit.

## `pampa-photos landscape`

The iNaturalist landscape subset.

**Usage**:

```console
$ pampa-photos landscape [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--help`: Show this message and exit.

## `pampa-photos fetch`

Download the photos of one source as Parquet shards.

**Usage**:

```console
$ pampa-photos fetch [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist`: the platform  [required]
* `--workers <int>`: downloads at once  [default: 8]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos mapillary-fetch`

Capped fetch of the mapillary:// photos (Graph API).

**Usage**:

```console
$ pampa-photos mapillary-fetch [OPTIONS]
```

**Options**:

* `--limit <int>`: photos to ask for in this run  [default: 2000]
* `--inputs FOLDER`: the folder of the private inputs (default: none, start from the index of the published dataset)  [env var: PHOTOS_INPUTS]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--token-file FILE`: the file of the Mapillary key (default: ~/.config/pampa/mapillary_token)  [env var: MLY_TOKEN_FILE]
* `--help`: Show this message and exit.

## `pampa-photos cap`

Photos above the cap of 1,000 per H3 cell, selected with a fixed seed (no change on the Hub).

**Usage**:

```console
$ pampa-photos cap [OPTIONS]
```

**Options**:

* `--out <path>`: default: cap/ in the work folder
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos rewrite-cap`

Remove the photos above the cap from the shards, the index and the flags.

**Usage**:

```console
$ pampa-photos rewrite-cap [OPTIONS]
```

**Options**:

* `--part K/N`: only the shards whose number is K mod N  [default: 0, 1]
* `--only-index / --no-only-index`: rewrite the index parts and the flags only  [default: no-only-index]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos private`

Move the images whose license does not allow sharing them to the private repo.

**Usage**:

```console
$ pampa-photos private [OPTIONS]
```

**Options**:

* `--part K/N`: only the shards whose number is K mod N  [default: 0, 1]
* `--check / --no-check`: compare the public files with the private repo (no change)  [default: no-check]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos shape`

The 360° check of the stored images: writes `is_360` to the flags table.

**Usage**:

```console
$ pampa-photos shape [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos location`

Location artifacts of the stored photos (index and captions): writes them to the flags table.

**Usage**:

```console
$ pampa-photos location [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos polygons`

The Corpus polygons that each stored photo was taken in: writes the polygons table.

**Usage**:

```console
$ pampa-photos polygons [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos embed`

SigLIP2 embeddings of the stored photos (GPU if any).

**Usage**:

```console
$ pampa-photos embed [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform  [required]
* `--part K/N`: only the shards whose number is K mod N  [default: 0, 1]
* `--budget-minutes <float>`: no new shard after this many minutes
* `--reverse / --no-reverse`: take the shards from the last one back  [default: no-reverse]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos landscape-embeddings`

Copy the embeddings of the landscape subset.

**Usage**:

```console
$ pampa-photos landscape-embeddings [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos landscape-score`

Landscape score of the embedded photos: one score file per platform.

**Usage**:

```console
$ pampa-photos landscape-score [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform
* `--thresholds / --no-thresholds`: give every source its quantile thresholds  [default: no-thresholds]
* `--calibrate / --no-calibrate`: fit the calibration of the negatives  [default: no-calibrate]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption`

Caption worker: the shards of the site queue (GPU, vLLM).

**Usage**:

```console
$ pampa-photos caption [OPTIONS]
```

**Options**:

* `--work <path>`: the work folder of the site  [required]
* `--job <str>`: the OAR job id of this worker  [required]
* `--model-dir <path>`: local model files (the weights are deleted once loaded)  [required]
* `--gpu-memory-gb <float>`: memory of the GPU, sizes vLLM  [required]
* `--budget-minutes <float>`: claim no shard after this  [required]
* `--model gemma|lfm`: the captioner  [default: gemma]
* `--prompt-version caption-v1|caption-v2`: the prompt  [default: caption-v2]
* `--max-new-tokens <int>`: token budget of the first try  [default: 1024]
* `--code-commit <str>`: commit of the code, recorded per row  [default: unknown]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos dispatch`

Keep caption workers running on Grid'5000 until done (exit 3: budget spent).

**Usage**:

```console
$ pampa-photos dispatch [OPTIONS]
```

**Options**:

* `--site <str>`: the site this launcher runs on  [required]
* `--budget-minutes <float>`: stop after this many minutes  [required]
* `--work <path>`: local folder for the collected captions  [required]
* `--code-commit <str>`: commit of the code  [env var: CODE_COMMIT; required]
* `--model gemma|lfm|lfm-embed`: the captioner  [default: lfm]
* `--poll-seconds <float>`: seconds between two cycles  [default: 60.0]
* `--code-dir <path>`: the code checkout (default: ~/pampa)
* `--trial <str>`: only these shards, published or not, their captions kept in ~/pampa-work/trial
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-embed`

Harrier embeddings of the captions (GPU if any).

**Usage**:

```console
$ pampa-photos caption-embed [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform  [required]
* `--model gemma4|lfm3_vl`: the captions  [default: gemma4]
* `--part K/N`: only the shards whose number is K mod N  [default: 0, 1]
* `--budget-minutes <float>`: no new shard after this many minutes
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-embed-queue`

Harrier embeddings of the caption shards of a site queue (GPU).

**Usage**:

```console
$ pampa-photos caption-embed-queue [OPTIONS]
```

**Options**:

* `--work <path>`: the work folder of the site  [required]
* `--job <str>`: the OAR job id of this worker  [required]
* `--model gemma4|lfm3_vl`: the captions  [required]
* `--model-dir <path>`: local copy of the embedding model  [required]
* `--budget-minutes <float>`: claim no shard after this  [required]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-check`

A worker's captions or embeddings against the published ones (exit 1 when they are too far).

**Usage**:

```console
$ pampa-photos caption-check [OPTIONS] {item}
```

**Arguments**:

* `item <str>`: the item of the queue: <source>/<shard or pack>  [required]

**Options**:

* `--folder <path>`: the outbox of the site: ~/pampa-work/outbox  [required]
* `--model gemma|lfm|lfm-embed`: the worker's model  [default: gemma]
* `--revision <str>`: tag or commit of the dataset to compare with  [default: main]
* `--help`: Show this message and exit.

## `pampa-photos caption-similarity`

Cosine of each photo's Gemma and LFM caption embeddings: writes it to the flags table.

**Usage**:

```console
$ pampa-photos caption-similarity [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-agreement`

Caption similarity against random pairs: the card's numbers and figures, written into dataset/.

**Usage**:

```console
$ pampa-photos caption-agreement [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-counts`

The captioned photos per H3 cell, all platforms pooled: the card's density map, into dataset/.

**Usage**:

```console
$ pampa-photos caption-counts [OPTIONS]
```

**Options**:

* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos caption-pca`

PCA maps of the caption embeddings, per platform.

**Usage**:

```console
$ pampa-photos caption-pca [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform  [required]
* `--model gemma4|lfm3_vl`: the captions  [default: gemma4]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos index`

Status of every photo of the source table.

**Usage**:

```console
$ pampa-photos index [OPTIONS]
```

**Options**:

* `--inputs FOLDER`: the folder of the private inputs (default: none, start from the index of the published dataset)  [env var: PHOTOS_INPUTS]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos maps`

The maps of each subset (or of one with --source).

**Usage**:

```console
$ pampa-photos maps [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos card`

The dataset card, with statistics from the index.

**Usage**:

```console
$ pampa-photos card [OPTIONS]
```

**Options**:

* `--publish / --no-publish`: send the card, or only write dataset/README.md  [default: publish]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos verify`

File sizes and duplicate photos on the Hub (exit 1 on a problem).

**Usage**:

```console
$ pampa-photos verify [OPTIONS]
```

**Options**:

* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

## `pampa-photos crosscheck`

Whether the tables, the borders and the card agree with each other (exit 1 on a problem).

**Usage**:

```console
$ pampa-photos crosscheck [OPTIONS]
```

**Options**:

* `--folder <path>`: where the release is, or goes (default: crosscheck/ in PHOTOS_WORK)
* `--revision <str>`: tag, commit or refs/pr/N of the dataset  [default: main]
* `--embeddings`: check the vectors too (tens of GB)
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--help`: Show this message and exit.

## `pampa-photos rebuild-check`

Make the published columns of a few photos again and compare them (exit 1 on a difference).

**Usage**:

```console
$ pampa-photos rebuild-check [OPTIONS]
```

**Options**:

* `--region <str>`: the region whose Corpus polygons are looked up again  [required]
* `--revision <str>`: tag, commit or refs/pr/N of the dataset  [default: main]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--help`: Show this message and exit.

## `pampa-photos explorer`

The sample of the explorer Space: one STEP, or all of them.

**Usage**:

```console
$ pampa-photos explorer [OPTIONS] {counts|means|plan|thumbs|captions|assemble|publish|all}
```

**Arguments**:

* `counts|means|plan|thumbs|captions|assemble|publish|all <str>`: [required]

**Options**:

* `--revision <str>`: commit of the dataset to read  [required]
* `--out <path>`: work folder of the steps (default: explorer/ in the work folder)
* `--part K/N`: only the shards whose number is K mod N  [default: 0, 1]
* `--workers <int>`: files read at once  [default: 8]
* `--processes <int>`: all: thumbnail processes at once  [default: 8]
* `--space <str>`: publish: the Space to update  [default: NoeFlandre/PAMPA-Photos-Explorer]
* `--sample-repo <str>`: publish: the dataset repo of the sample  [default: NoeFlandre/PAMPA-Photos]
* `--code-only / --no-code-only`: publish: send the code, not the sample  [default: no-code-only]
* `--publish / --no-publish`: all: open the pull requests at the end  [default: publish]
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--requests-per-second NUMBER`: the most requests that one process sends to the Hub in a second (default: 10)  [env var: EXPLORER_REQUESTS_PER_SECOND]
* `--help`: Show this message and exit.

## `pampa-photos landscape-mosaic`

Mosaics of the landscape score bands, for the card.

**Usage**:

```console
$ pampa-photos landscape-mosaic [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--help`: Show this message and exit.

**Commands**:

* `preview`: Quantile rows of the mosaic, written to...
* `publish`: The mosaics of the thresholds, uploaded to...

### `pampa-photos landscape-mosaic preview`

Quantile rows of the mosaic, written to --out.

**Usage**:

```console
$ pampa-photos landscape-mosaic preview [OPTIONS]
```

**Options**:

* `--out <path>`: default: preview/ in the work folder
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

### `pampa-photos landscape-mosaic publish`

The mosaics of the thresholds, uploaded to the dataset.

**Usage**:

```console
$ pampa-photos landscape-mosaic publish [OPTIONS]
```

**Options**:

* `--source mapillary|flickr|inaturalist|wikimedia|iwildcam|snapshotusa|wildobs|wildlife_insights`: the platform
* `--work FOLDER`: the work folder (default: work)  [env var: PHOTOS_WORK]
* `--pr N`: the open pull request to read and add to: its number, or refs/pr/N (default: read main, open a new one)  [env var: PHOTOS_PR]
* `--help`: Show this message and exit.

