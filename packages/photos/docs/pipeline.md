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
private               the images whose license does not allow sharing them, to the private repo -> the private dataset
```

Every step is a command of one command line: `pampa-photos <command>` (or `python -m pampa_photos <command>`).
The [Commands](commands.md) page lists them with their options. `pampa-photos --help` lists them too, and `pampa-photos <command> --help` shows the options of one. The exit status
is 0 when the step finished, 1 when it failed (or `verify` or `crosscheck` found a problem), 2 on a usage error (an unknown command
or option, a bad value), and for `dispatch` 3 when its time budget is spent.
Many steps share three options, which can also be set once for all in the environment: `--pr` or `PHOTOS_PR` (see below),
`--inputs` or `PHOTOS_INPUTS` (folder with `raw/`, `ananthu/`, `data/photos/`), `--work` or `PHOTOS_WORK` (work folder). `HF_TOKEN`
is the write token, never committed.

No step writes to the main branch of the dataset. The first commit of a step opens a pull request, its later
commits join it, and the log names it (`refs/pr/N`). To put several steps or jobs in one pull request, give
each `--pr N`, or set `PHOTOS_PR`: each step then reads that pull request instead of main, so it finds what the steps
before it wrote, and adds to it. `pampa-photos open-pr "<title>"` opens an empty one for jobs that start together.
A pull request opened that way is a draft until you publish it on the Hub.

A step that reads main does not see an open pull request. Give `--pr N` to continue a job that was stopped, or
merge first. `private` writes to two datasets: merge its pull request on the private one first.

Parquet files on the Hub are kept under 50 MB so the Hub can preview them, and no folder holds more than 10,000 files.
Five files are larger, and `verify` accepts them by name, with the reasons in its code (`LARGE_FILES`): the copied
iNaturalist source table, the Mapillary scores and three files the explorer Space reads. The Hub allows 128 commits
per hour, so writes are batched: `CommitBuffer` sends about 1 GB per commit, and the caption launcher is the only
writer of the captions, at most one commit of up to 1,000 files every 10 minutes. A rate-limited commit (429) waits
and tries again.

`fetch` resumes: photos already on the Hub with status `ok`, or refused for good (`http_403`, `http_404`,
`http_410`), are skipped. The captions resume from the Hub: a shard with a caption file is never captioned again.

## Memory

Every step that needs no GPU runs on a computer with 16 GB of memory. The highest use of memory, on the tables of
all 8.9 million photos:

| Step | Memory |
|---|---|
| `landscape-embeddings` | 8.3 GB |
| `index` | 8.1 GB |
| `explorer assemble` | 7.6 GB |
| `explorer thumbs`, 8 processes at once | 7.3 GB |
| `explorer plan` | 7.1 GB |
| `cap` | 6.8 GB |
| `explorer means` | 6.5 GB |
| `explorer counts` | 5.9 GB |
| `location` | 5.7 GB |
| | `manifest` | 4.4 GB |
| `caption-similarity` | 4.3 GB |
| `landscape-mosaic` | 4.3 GB |
| `landscape` | 3.4 GB |
| `card` | 3.2 GB |
| `caption-counts` | 3.2 GB |
| `maps` | 2.8 GB |
| `explorer captions` | 2.6 GB |
| `verify` | 2.1 GB |

Every week, `make limits` runs `index`, `landscape-embeddings` and three steps of the explorer on made-up data, and
fails when one needs more memory or time than its limit (`tests/limits/steps.py`).

The steps of the explorer hold a part of their result at a time. `explorer means` reads the caption embeddings
(35 GB) four times, once for each 300,000 sums, so keep them on a local disk. `explorer all` makes the thumbnails and
reads the captions together: add the two numbers. `--workers` and `--processes` set how many image shards are in memory
at once, about 100 MB each: 8 and 8, the defaults, fit 16 GB.
