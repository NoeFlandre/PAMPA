<!-- Written by "make commands" from the code. Do not edit. -->
# Commands

Evaluate the PAMPA Corpus and photo captions against land-cover maps, one step per command.

**Usage**:

```console
$ pampa-assessment [OPTIONS] COMMAND [ARGS]...
```

**Options**:

* `--details`: Show the full details of an error. Goes before the command.
* `--help`: Show this message and exit.

**Commands**:

* `prepare-worldcover`: WorldCover pool
* `prepare-translated`: Translated pool and its matched English pool
* `prepare`: Build the order and legend
* `label-corpus-worldcover`: WorldCover labels of one file of the...
* `label-corpus-eunis`: EUNIS labels of one file of the corpus'...
* `publish-corpus-labels`: Push the corpus' EUNIS or WorldCover...
* `prepare-photos-worldcover`: Build the WorldCover photo pool and order
* `prepare-photos`: Build the photo pool and order
* `photo-root`: Set up one captioner's run
* `work`: Answer queued items on one GPU
* `dispatch`: Run the launcher of a run, then score and...
* `answers-check`: Compare a run's answers with a pool's...
* `knn-vectors`: Keep the sample's vectors
* `sample-shapes`: Keep the polygons of the sample, for its...
* `knn-embed`: Embed the sample sentences with no stored...
* `knn`: Run the KNN evaluation on one GPU, or on...
* `knn-places`: Run the per-place KNN on one GPU, or on...
* `knn-root`: Set up a run root from a published pool,...
* `knn-compare`: Compare the processor's search with a...
* `knn-geo`: Run and publish the location-only nearest...
* `location-gap`: Compare text and location-only neighbours...
* `fetch`: Download the published results
* `finalize`: Score the answers and draw the maps
* `publish`: Upload one pool to the Hub, in one pull...
* `crosscheck`: Check that a release's tables agree with...
* `rebuild-check`: Make some pools again from the maps and...
* `redraw-maps`: Redraw every published map, in one pull...
* `refresh-card`: Redraw the root card's charts, the results...
* `folder-cards`: Rewrite every pool folder's short card and...
* `root-files`: Write the root CITATION.cff and STAC...
* `retag`: Tag every table of a method other than the...
* `held-out`: Score the language model on the nearest...
* `polygon-ids`: Name the polygons of every pool of...
* `captioners`: Compare the two captioners on the same...
* `balanced`: Score each pair of sentence pools on the...
* `balanced-neighbours`: Print how much the nearest neighbours'...
* `sources`: Score the land-use sentences per source,...
* `publish-comparison`: Upload several pools and the card's...

## `pampa-assessment prepare-worldcover`

WorldCover pool

**Usage**:

```console
$ pampa-assessment prepare-worldcover [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--round lfm25-dspark-p2fb4856|gemma4-e4b-p2fb4856`: [required]
* `--parts <int>`: [default: 16]
* `--workers <int>`: [default: 16]
* `--oversample <int>`: [default: 140000]
* `--landuse yes|no`: [default: yes]
* `--help`: Show this message and exit.

## `pampa-assessment prepare-translated`

Translated pool and its matched English pool

**Usage**:

```console
$ pampa-assessment prepare-translated [OPTIONS]
```

**Options**:

* `--folder <path>`: [required]
* `--round lfm25-dspark-p2fb4856|gemma4-e4b-p2fb4856`: [required]
* `--task eunis|worldcover`: [required]
* `--translated <path>`: [required]
* `--matched <path>`: [required]
* `--workers <int>`: [default: 16]
* `--oversample <int>`: [default: 140000]
* `--help`: Show this message and exit.

## `pampa-assessment prepare`

Build the order and legend

**Usage**:

```console
$ pampa-assessment prepare [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--parts <int>`: [default: 16]
* `--landuse yes|no`: [default: yes]
* `--round lfm25-dspark-p2fb4856|gemma4-e4b-p2fb4856`: The labelling round whose land-use decisions pick the sentences  [default: lfm25-dspark-p2fb4856]
* `--help`: Show this message and exit.

## `pampa-assessment label-corpus-worldcover`

WorldCover labels of one file of the corpus' polygons

**Usage**:

```console
$ pampa-assessment label-corpus-worldcover [OPTIONS]
```

**Options**:

* `--file <str>`: A file of polygons/shapes/, as named on the Hub  [required]
* `--revision <str>`: The corpus commit to read  [required]
* `--out <path>`: [required]
* `--workers <int>`: [default: 64]
* `--help`: Show this message and exit.

## `pampa-assessment label-corpus-eunis`

EUNIS labels of one file of the corpus' polygons

**Usage**:

```console
$ pampa-assessment label-corpus-eunis [OPTIONS]
```

**Options**:

* `--file <str>`: A file of polygons/shapes/, as named on the Hub  [required]
* `--revision <str>`: The corpus commit to read  [required]
* `--out <path>`: [required]
* `--workers <int>`: [default: 8]
* `--help`: Show this message and exit.

## `pampa-assessment publish-corpus-labels`

Push the corpus' EUNIS or WorldCover labels in one pull request

**Usage**:

```console
$ pampa-assessment publish-corpus-labels [OPTIONS]
```

**Options**:

* `--folder <path>`: [required]
* `--revision <str>`: The corpus commit the labels were read from  [required]
* `--task eunis|worldcover`: [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment prepare-photos-worldcover`

Build the WorldCover photo pool and order

**Usage**:

```console
$ pampa-assessment prepare-photos-worldcover [OPTIONS]
```

**Options**:

* `--compact <path>`: [required]
* `--index <path>`: [required]
* `--out <path>`: [required]
* `--workers <int>`: [default: 16]
* `--oversample <int>`: [default: 130000]
* `--help`: Show this message and exit.

## `pampa-assessment prepare-photos`

Build the photo pool and order

**Usage**:

```console
$ pampa-assessment prepare-photos [OPTIONS]
```

**Options**:

* `--compact <path>`: [required]
* `--index <path>`: [required]
* `--raster <path>`: [required]
* `--out <path>`: [required]
* `--help`: Show this message and exit.

## `pampa-assessment photo-root`

Set up one captioner's run

**Usage**:

```console
$ pampa-assessment photo-root [OPTIONS]
```

**Options**:

* `--folder <path>`: [required]
* `--root <path>`: The run root  [required]
* `--model gemma4|lfm3_vl`: [required]
* `--legend <path>`
* `--task eunis|worldcover`: [default: eunis]
* `--revision <str>`: [default: f5e6790298c97426c132489d1e5489139421cbc9]
* `--help`: Show this message and exit.

## `pampa-assessment work`

Answer queued items on one GPU

**Usage**:

```console
$ pampa-assessment work [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--job <str>`: [required]
* `--model-dir <path>`: [required]
* `--walltime-minutes <int>`: [required]
* `--gpu-memory-mib <int>`: [required]
* `--gpu <str>`: [required]
* `--help`: Show this message and exit.

## `pampa-assessment dispatch`

Run the launcher of a run, then score and publish it

**Usage**:

```console
$ pampa-assessment dispatch [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--name <str>`: The launcher's name, the first part of its jobs' names  [required]
* `--budget-minutes <float>`: Stop after this long  [required]
* `--poll-seconds <float>`: The time between two looks at the sites  [default: 60.0]
* `--publish / --no-publish`: Publish when every item is in, else only score (COLLECTED)  [default: publish]
* `--help`: Show this message and exit.

## `pampa-assessment answers-check`

Compare a run's answers with a pool's published ones (exit 1 on a miss)

**Usage**:

```console
$ pampa-assessment answers-check [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--pool eunis/sentences/yes/lfm25|eunis/sentences/no/lfm25|eunis/sentences/yes/gemma4|eunis/sentences/no/gemma4|eunis/photos/gemma4|eunis/photos/lfm3_vl|worldcover/sentences/yes/lfm25|worldcover/sentences/no/lfm25|worldcover/sentences/yes/gemma4|worldcover/sentences/no/gemma4|worldcover/photos/gemma4|worldcover/photos/lfm3_vl|eunis/sentences/translated/lfm25|eunis/sentences/translated/gemma4|eunis/sentences/matched/lfm25|eunis/sentences/matched/gemma4|worldcover/sentences/translated/lfm25|worldcover/sentences/translated/gemma4|worldcover/sentences/matched/lfm25|worldcover/sentences/matched/gemma4`: The run's published pool folder  [required]
* `--help`: Show this message and exit.

## `pampa-assessment knn-vectors`

Keep the sample's vectors

**Usage**:

```console
$ pampa-assessment knn-vectors [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--limit <int>`: Read only the first files of the folder: enough for knn-compare, not for knn
* `--help`: Show this message and exit.

## `pampa-assessment sample-shapes`

Keep the polygons of the sample, for its map (CPU)

**Usage**:

```console
$ pampa-assessment sample-shapes [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--help`: Show this message and exit.

## `pampa-assessment knn-embed`

Embed the sample sentences with no stored vector (GPU)

**Usage**:

```console
$ pampa-assessment knn-embed [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--model-dir <path>`: [required]
* `--max-tokens <int>`: [default: 512]
* `--help`: Show this message and exit.

## `pampa-assessment knn`

Run the KNN evaluation on one GPU, or on the processor

**Usage**:

```console
$ pampa-assessment knn [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--device gpu|cpu`: Search on one GPU, or on the processor of any computer  [default: gpu]
* `--help`: Show this message and exit.

## `pampa-assessment knn-places`

Run the per-place KNN on one GPU, or on the processor

**Usage**:

```console
$ pampa-assessment knn-places [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--device gpu|cpu`: Search on one GPU, or on the processor of any computer  [default: gpu]
* `--help`: Show this message and exit.

## `pampa-assessment knn-root`

Set up a run root from a published pool, for its nearest neighbours

**Usage**:

```console
$ pampa-assessment knn-root [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--pool eunis/sentences/yes/lfm25|eunis/sentences/no/lfm25|eunis/sentences/yes/gemma4|eunis/sentences/no/gemma4|eunis/photos/gemma4|eunis/photos/lfm3_vl|worldcover/sentences/yes/lfm25|worldcover/sentences/no/lfm25|worldcover/sentences/yes/gemma4|worldcover/sentences/no/gemma4|worldcover/photos/gemma4|worldcover/photos/lfm3_vl|eunis/sentences/translated/lfm25|eunis/sentences/translated/gemma4|eunis/sentences/matched/lfm25|eunis/sentences/matched/gemma4|worldcover/sentences/translated/lfm25|worldcover/sentences/translated/gemma4|worldcover/sentences/matched/lfm25|worldcover/sentences/matched/gemma4`: The run's published pool folder  [required]
* `--limit <int>`: Keep only the first rows of the sample  [default: 100000]
* `--broken`: Take the true classes of the last row away: its item crashes
* `--help`: Show this message and exit.

## `pampa-assessment knn-compare`

Compare the processor's search with a pool's published neighbours

**Usage**:

```console
$ pampa-assessment knn-compare [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--pool eunis/sentences/yes/lfm25|eunis/sentences/no/lfm25|eunis/sentences/yes/gemma4|eunis/sentences/no/gemma4|eunis/photos/gemma4|eunis/photos/lfm3_vl|worldcover/sentences/yes/lfm25|worldcover/sentences/no/lfm25|worldcover/sentences/yes/gemma4|worldcover/sentences/no/gemma4|worldcover/photos/gemma4|worldcover/photos/lfm3_vl|eunis/sentences/translated/lfm25|eunis/sentences/translated/gemma4|eunis/sentences/matched/lfm25|eunis/sentences/matched/gemma4|worldcover/sentences/translated/lfm25|worldcover/sentences/translated/gemma4|worldcover/sentences/matched/lfm25|worldcover/sentences/matched/gemma4`: The run's published pool folder  [required]
* `--help`: Show this message and exit.

## `pampa-assessment knn-geo`

Run and publish the location-only nearest neighbours of one root (CPU)

**Usage**:

```console
$ pampa-assessment knn-geo [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--pool eunis/sentences/yes/lfm25|eunis/sentences/no/lfm25|eunis/sentences/yes/gemma4|eunis/sentences/no/gemma4|eunis/photos/gemma4|eunis/photos/lfm3_vl|worldcover/sentences/yes/lfm25|worldcover/sentences/no/lfm25|worldcover/sentences/yes/gemma4|worldcover/sentences/no/gemma4|worldcover/photos/gemma4|worldcover/photos/lfm3_vl|eunis/sentences/translated/lfm25|eunis/sentences/translated/gemma4|eunis/sentences/matched/lfm25|eunis/sentences/matched/gemma4|worldcover/sentences/translated/lfm25|worldcover/sentences/translated/gemma4|worldcover/sentences/matched/lfm25|worldcover/sentences/matched/gemma4`: The run's published pool folder  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment location-gap`

Compare text and location-only neighbours at the card's k, one pull request

**Usage**:

```console
$ pampa-assessment location-gap [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment fetch`

Download the published results

**Usage**:

```console
$ pampa-assessment fetch [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--help`: Show this message and exit.

## `pampa-assessment finalize`

Score the answers and draw the maps

**Usage**:

```console
$ pampa-assessment finalize [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--help`: Show this message and exit.

## `pampa-assessment publish`

Upload one pool to the Hub, in one pull request

**Usage**:

```console
$ pampa-assessment publish [OPTIONS]
```

**Options**:

* `--root <path>`: The run root  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment crosscheck`

Check that a release's tables agree with each other and with its card

**Usage**:

```console
$ pampa-assessment crosscheck [OPTIONS]
```

**Options**:

* `--folder <path>`: Where to download the release, or where it already is  [required]
* `--revision <str>`: Tag, commit or refs/pr/N of the dataset  [default: main]
* `--help`: Show this message and exit.

## `pampa-assessment rebuild-check`

Make some pools again from the maps and the sample, and compare them

**Usage**:

```console
$ pampa-assessment rebuild-check [OPTIONS]
```

**Options**:

* `--pool eunis/sentences/yes/lfm25|eunis/sentences/no/lfm25|eunis/sentences/yes/gemma4|eunis/sentences/no/gemma4|eunis/photos/gemma4|eunis/photos/lfm3_vl|worldcover/sentences/yes/lfm25|worldcover/sentences/no/lfm25|worldcover/sentences/yes/gemma4|worldcover/sentences/no/gemma4|worldcover/photos/gemma4|worldcover/photos/lfm3_vl|eunis/sentences/translated/lfm25|eunis/sentences/translated/gemma4|eunis/sentences/matched/lfm25|eunis/sentences/matched/gemma4|worldcover/sentences/translated/lfm25|worldcover/sentences/translated/gemma4|worldcover/sentences/matched/lfm25|worldcover/sentences/matched/gemma4`: A pool to make again. Repeat it for more  [required]
* `--region <str>`: The region whose true classes are read on the maps again  [required]
* `--work <path>`: The folder of the downloads. The maps in it are used again  [required]
* `--revision <str>`: Tag, commit or refs/pr/N of the dataset  [default: main]
* `--help`: Show this message and exit.

## `pampa-assessment redraw-maps`

Redraw every published map, in one pull request

**Usage**:

```console
$ pampa-assessment redraw-maps [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment refresh-card`

Redraw the root card's charts, the results table and the folder cards, as a Hub pull request

**Usage**:

```console
$ pampa-assessment refresh-card [OPTIONS]
```

**Options**:

* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment folder-cards`

Rewrite every pool folder's short card and delete retired files, as one Hub pull request

**Usage**:

```console
$ pampa-assessment folder-cards [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment root-files`

Write the root CITATION.cff and STAC Collection into a download

**Usage**:

```console
$ pampa-assessment root-files [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--version <str>`: The dataset version, as v2.2  [required]
* `--help`: Show this message and exit.

## `pampa-assessment retag`

Tag every table of a method other than the language model again, one pull request

**Usage**:

```console
$ pampa-assessment retag [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment held-out`

Score the language model on the nearest neighbours' test texts, one pull request

**Usage**:

```console
$ pampa-assessment held-out [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment polygon-ids`

Name the polygons of every pool of sentences by their ids in the Corpus of today, one pull request

**Usage**:

```console
$ pampa-assessment polygon-ids [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment captioners`

Compare the two captioners on the same test photos, one pull request

**Usage**:

```console
$ pampa-assessment captioners [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment balanced`

Score each pair of sentence pools on the cells both hold, at one class mix, one pull request

**Usage**:

```console
$ pampa-assessment balanced [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment balanced-neighbours`

Print how much the nearest neighbours' micro F1 changes within each pair of sentence pools, on the test texts of the cells both hold, at one class mix

**Usage**:

```console
$ pampa-assessment balanced-neighbours [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--help`: Show this message and exit.

## `pampa-assessment sources`

Score the land-use sentences per source, one pull request

**Usage**:

```console
$ pampa-assessment sources [OPTIONS]
```

**Options**:

* `--folder <path>`: Local copy of the published files  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

## `pampa-assessment publish-comparison`

Upload several pools and the card's drawing, one pull request

**Usage**:

```console
$ pampa-assessment publish-comparison [OPTIONS]
```

**Options**:

* `--root <list[Path]>`: A run root (repeat for each)  [required]
* `--pr N`: Add to this open Hub pull request (its number, or refs/pr/N) instead of opening one
* `--help`: Show this message and exit.

