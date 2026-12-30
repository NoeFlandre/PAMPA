# How it's built

A method reads one text, a corpus sentence or a photo caption, and names the land classes of the place it describes. Two
maps give the truth: the EUNIS habitat map, at three levels, and ESA WorldCover 2021, at one. The results are on the
[dataset card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment). Every command and its options are on the
[Commands](commands.md) page. The published runs were made [on Grid'5000](grid5000.md).

## Pools

A pool is a set of texts with their true classes. Only the way it is built differs, and all the rest is the same.

| Pool | Built by | Truth |
|---|---|---|
| EUNIS, corpus sentences (`yes`, `no`) | `prepare` | every class that covers 10% or more of the sentence's polygon |
| EUNIS, translated and matched English | `prepare-translated` | the same |
| WorldCover, corpus sentences | `prepare-worldcover`, `prepare-translated --task worldcover` | the same, on the WorldCover map |
| EUNIS, photo captions | `prepare-photos`, then `photo-root` per captioner | the class of the pixel under the photo |
| WorldCover, photo captions | `prepare-photos-worldcover`, then `photo-root` | the same |

- **Sentences** are written in English (`translation = original`), linked to exactly one polygon with a label, and marked
  `yes` or `no` by one labelling round (LFM2.5 or Gemma).
- **Translated** pools read the English text that the corpus made from another language. They come from other places than English
  sentences, so each has a **matched** pool: English sentences from the same H3 cells, in the same order. Both are also
  scored per source language, for the eight most common.
- **Photos** are judged by their captions only, never by their image.

The corpus publishes the labels of its polygons for anyone to use: `label-corpus-eunis` and `label-corpus-worldcover` write
them, with the same code as the pools, and `publish-corpus-labels` sends them to a pull request.

## Steps

1. **Order.** A seeded round-robin over H3 cells of resolution 5, whose first 100,000 texts are the sample. Any prefix
   is balanced ([ADR 0003](adr/0003-balanced-sampling.md)).
2. **Answer** (`work`). Qwen3.5-9B on vLLM, greedy, repetition penalty 1.1, no thinking, up to 4,096 new tokens. The prompts are
   `zero-shot-v2` (EUNIS) and `worldcover-zero-shot-v1`. The answer is the last `FINAL:` line. An answer that cannot be read
   counts as empty, and the reason is kept.
3. **Score** (`finalize`). Micro and macro F1 on the first 1,000, 10,000 and 100,000 texts, against the most frequent class. A
   parent class is true when one of its children is. Every score has a 95% interval from 1,000 resamples of the texts.
4. **Publish** (`publish`, `publish-comparison`). Tables go to a pull request of the dataset, one folder per pool, with one folder per
   method inside. `layout.py` names every file.

The model and prompt were chosen on the first 1,000 sentences. `settings.py` pins the model, the seed (42) and the revisions of the
datasets, and each pool's `summary.json` records those it was scored on.

## Nearest neighbours

The second method has no language model. Each cell belongs to a larger one of resolution 2 (about 87,000 km²), and a seeded 20% of
these are test regions. A test text takes every class held by at least half of its k nearest neighbours outside those regions,
or else the most held one, for k in 1, 5, 10, 25 and 50. A text that also appears in the test is never a neighbour. The
neighbours come from the 100,000 texts of the sample alone, the ones the language model reads.

- **Per text** (`knn-vectors`, `knn-embed`, `knn`). Vectors are the corpus's own (`harrier-oss-v1-0.6b`). `knn-embed` makes the
  missing ones, and `knn` refuses to run while a test text has none.
- **Per place** (`knn-places`). A place is a polygon, and its vector the mean of its texts' vectors. Scores are also given by number of
  texts per place.
- **By location only** (`knn-geo`). The text is never read: a text's vector is the centre of its cell on the globe, so its
  neighbours are the closest ones on the map. It tells whether the first two read the text or the place. `location-gap` compares
  them, with a 95% interval over the same test texts.

`held-out` scores the language model on the same test texts, so that the card compares all methods on the same ones. `balanced`
compares each pair of sentence pools on the cells both hold, with the same mix of classes. It scores the language model, on all
its texts. `balanced-neighbours` prints the same comparison for the nearest neighbours by text, on their test texts at k = 25: both
micro F1 and their difference, with a 95% interval over resamples of the texts. It publishes nothing and prints one line per
pair. `captioners` compares the two captioners, whose pools hold the same photos: both scores of each method on the test photos, and
their difference with a 95% interval over resamples of the same photos.

## Scores per source

`sources` scores the held-out sentences on land use by where they come from: Wikipedia, websites, OpenStreetMap descriptions or
Wikivoyage. It writes `results/sources.parquet`, with every method at level 1 and k = 25, in two ways:

- **`sampled`**: the texts of each source as they are. Do not rank the sources on these scores: each source describes other places, and
  a source with many built-up places is easier.
- **`same`**: the texts weighted so that Wikipedia, websites and descriptions have the same mix of classes, as in `balanced`. All cells
  are kept, since few hold texts of two sources. Wikivoyage has too few texts.

The neighbours of a text come from every source. The 95% intervals resample the test regions, not the texts, because the texts of one
region look alike. They are wider than those of the other tables. The answers do not say the source of a text, so the command looks it up in the
version of the Corpus that each pool was made from, and keeps it in `results/text_sources.parquet`.

## The published card and tables

Every command that writes to the Hub opens a pull request, or adds to an open one with `--pr refs/pr/N`. Versions are
tagged by hand once merged.

| Command | What it writes again, from the published files |
|---|---|
| `refresh-card` | the charts of the root card, every folder card and `results/metrics.parquet` |
| `folder-cards` | the folder cards alone |
| `sources` | `results/sources.parquet` and `results/text_sources.parquet` |
| `retag` | the columns that say what each table was made from |
| `polygon-ids` | the `polygon_id` of every sentence and place |
| `redraw-maps` | every map |
| `root-files` | `CITATION.cff` and the STAC Collection |

The pools were made from versions of the Corpus that named the polygons of Wikipedia and Wikivoyage by another number
(see [#226](https://github.com/NoeFlandre/PAMPA/issues/226)). `polygon-ids` looks each sentence up in the Corpus of today and
writes the OpenStreetMap id. Run it again after publishing a pool made from a Corpus before v5.0. In `knn_places/` and
`location_places/`, `id` keeps the id of the run, because the intervals depend on it, and `polygon_id` is the polygon. A few
polygons were two places in a run, once under each number. A few places held the sentences of two polygons, and their `polygon_id` is
empty.

No command writes the text of the root card: it is edited by hand on the Hub, and `refresh-card` refuses one that links to a
missing file. A new pool is added by hand to the `configs` at its top.

## On a normal computer

Only `work` and `knn-embed` need a GPU. The other steps fit in 16 GB of memory. The largest, on 4 cores, on made-up tables of the full
size and without the downloads and the maps:

| Step | Reads | Time | Memory |
|---|---|---|---|
| `prepare --landuse no` | 108.6 million sentences | 2 min 38 s | 5.4 GB |
| `prepare-worldcover --landuse no` | 108.6 million sentences | 1 min 52 s | 4.9 GB |
| `prepare-translated --task worldcover` | 108.6 million sentences | 2 min 30 s | 6.7 GB |
| `prepare-photos`, `prepare-photos-worldcover` | 9.0 million captions of each model | 31 s | 3.8 GB |
| `knn --device cpu`, `knn-places --device cpu` | 96,878 texts | 15 s | 1.3 GB |
| `finalize` | 100,000 answers | 25 s | 1.3 GB |

To check the neighbours of a published pool, in under a minute and with one download of 0.4 GB:

```bash
pool=worldcover/sentences/yes/lfm25
pampa-assessment knn-root --root check --pool $pool     # the sample and its true classes, from the published answers
pampa-assessment knn-vectors --root check --limit 1     # the texts whose vector is in the corpus's first file
pampa-assessment knn-compare --root check --pool $pool  # the processor's neighbours beside the published ones
```

It finds 99.6% of the published neighbours, not all: the GPU rounds each similarity to half precision, and the published runs
embedded their texts again and did not keep the vectors. Without `--limit`, `knn-vectors` reads all 47 GB, and
`knn --device cpu` then gives the scores too. The vectors of the `no` and photo pools are not in the corpus: embed their texts first.
