# How it's built

```
open-pr               an empty pull request on the dataset, for jobs to share      -> its name, refs/pr/N

# Photos
manifest              every photo with a public https link                        -> manifest.parquet (local)
landscape             the iNaturalist landscape subset, as manifest rows (source inaturalist)
fetch                 download per source, shards of about 40 MB of images        -> data/<source>/shard-NNNNN.parquet
mapillary-fetch       the mapillary:// rows through the Graph API, capped          -> data/mapillary/shard-NNNNN.parquet
cap                   the photos above the cap of 1,000 per H3 cell, seeded (no change on the Hub)
rewrite-cap           remove those photos from the shards, the index and the flags
index                 status of every photo of the source table                   -> index/part-NNNNN.parquet
shape                 360° check of the stored images (is_360)                    -> flags/<source>/shards-AAAAA-BBBBB.parquet
location              location artifacts from the index and captions (bad, coarse, -> the same flags table
                      stacked, at sea, aircraft view, not a photo, bad timestamp)
polygons              the Corpus polygons that each stored photo was taken in    -> polygons/<source>/train-00000-of-00001.parquet

# Image embeddings and landscape score
embed                 SigLIP2 embedding of each stored photo                      -> embeddings/<source>/shard-NNNNN.parquet
landscape-embeddings  the stored iNaturalist photos' embeddings, copied        -> embeddings/inaturalist/shards-AAAAA-BBBBB.parquet
landscape-score       landscape score of each embedded photo (one prompt)         -> scores/<source>/train-00000-of-00001.parquet
landscape-mosaic      three thresholds per source, one mosaic each                -> assets/mosaics/<source>.jpg

# Captions, by Gemma 4 E4B-it and LFM3-VL-2B
dispatch              caption workers on Grid'5000 GPUs until every shard is done -> captions/<model>/<source>/shard-NNNNN.parquet
caption               one caption worker (run by dispatch, one GPU)
caption-embed         Harrier embedding of each caption                           -> caption_embeddings/<model>/<source>/
caption-embed-queue   the same, for the shards of a site queue (GPU)
caption-check         a worker's captions or embeddings against the published ones, after a library update
caption-similarity    cosine of each photo's two caption embeddings               -> caption_similarity in the flags table
caption-agreement     the same cosine against random pairs: card numbers, figures -> dataset/caption_agreement.json, dataset/assets/
caption-counts        captioned photos per H3 cell, all platforms pooled          -> dataset/assets/maps/caption_counts.png
caption-pca           PCA maps of the caption embeddings, per platform            -> assets/maps/caption_pca/

# Publication
maps                  two maps (counts, PCA) of each subset, landscape and platforms -> assets/maps/
card                  dataset card, statistics computed from the index            -> README.md and stac/collection.json of the dataset
explorer              the sample of the explorer Space, step by step or `all`    -> the Space and its data repository
verify                every file under 50 MB (except those named in `LARGE_FILES`), one file per shard number, each photo once -> report, exit status 1 on failure
crosscheck            the tables, card and STAC file of a version agree with each other -> report, exit status 1 on failure
rebuild-check         the columns of a few photos, made again from their images and vectors -> report, exit status 1 on a difference
private               the images whose license does not allow sharing them, to the private repo -> the private dataset
```

Every step is a command, `pampa-photos <command>`, and the [Commands](commands.md) page lists their options. The exit
status is 0 when the step finished, 1 when it failed or found a problem, 2 on a wrong option, and for `dispatch` 3
when its time is up.

Many steps share three options, which can also be set once for all in the environment:

| Option | Variable | What |
|---|---|---|
| `--inputs` | `PHOTOS_INPUTS` | the folder of the private inputs, `raw/` and `ananthu/`. Without it, the steps start from the published index |
| `--work` | `PHOTOS_WORK` | the work folder |
| `--pr` | `PHOTOS_PR` | the pull request that the steps share, see below |
| | `PHOTOS_REPO` | the dataset to read and write (default: `NoeFlandre/PAMPA-Photos`) |
| | `HF_TOKEN` | the Hub token, with write access |

## Start from the published photos

`manifest`, `mapillary-fetch` and `index` start from a list of photos. Without `--inputs`, that list is the `index` of the
published dataset, so anyone can run them. Create an empty dataset of your own on the Hub and name it in `PHOTOS_REPO`: the steps
then read and write your dataset, and `fetch` does not skip the photos that ours already holds.

| Platform | How to get its photos again |
|---|---|
| Flickr, iNaturalist | `manifest`, then `fetch`. The photos deleted since are gone |
| Mapillary | `mapillary-fetch` with your own key, about one photo a second. Raise `--limit`, 2,000 by default |
| Wikimedia, the camera traps | no step downloads them: copy their folders of `data/` from the published dataset |

`manifest` leaves out the photos whose license does not allow sharing them, about 2.1 million, nearly all from Flickr. Their
rows stay in the index.

**What cannot be rebuilt.** The first list of photos is a private table. The published index holds only the photos kept after the
cap of 1,000 per H3 cell, and nothing public lists the others. So nobody outside can make that first list again, or check or
change which photos the cap kept.

## How it writes to the Hub

No step writes to the main branch of the dataset. The first commit of a step opens a pull request, its later commits
join it, and the log names it (`refs/pr/N`). With `--pr N`, a step reads that pull request instead of main and adds
to it, so use it to put several steps in one or to go on with a job that was stopped. `pampa-photos open-pr "<title>"` opens an
empty one, a draft until you publish it on the Hub. `private` writes to two datasets: merge its pull request on the private one
first.

Files are kept under 50 MB so that the Hub can show them, and folders under 10,000 files. `verify` accepts five larger ones by
name, with the reasons in its code (`LARGE_FILES`). The Hub allows 128 commits per hour, so writes are grouped: about 1 GB per
commit, and for the captions one commit every 10 minutes, by the launcher alone.

`fetch` skips the photos already on the Hub and those refused for good (`http_403`, `http_404`, `http_410`). A shard
with a caption file is never captioned again.

## Memory

Every step that needs no GPU runs on a computer with 16 GB of memory. The highest use, on the tables of all 8.9 million photos:

| Step | Memory |
|---|---|
| `landscape-embeddings`, `index` | 8.3 GB |
| `explorer assemble`, `explorer plan`, `explorer thumbs` with 8 processes | 7.6 GB |
| `cap`, `explorer means` | 6.8 GB |
| `explorer counts`, `location` | 5.9 GB |
| `polygons` | 5.2 GB |
| `manifest`, `caption-similarity`, `landscape-mosaic` | 4.4 GB |
| the others | 3.4 GB or less |

`explorer means` reads the caption embeddings (35 GB) four times, so keep them on a local disk. `explorer all` makes the
thumbnails and reads the captions (2.6 GB) together. `--workers` and `--processes` set how many image shards are in memory at once,
about 100 MB each: 8 and 8, the defaults, fit 16 GB.
