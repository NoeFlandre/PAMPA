---
pretty_name: PAMPA Photos
license:
- cc-by-2.0
- other
size_categories:
- 1M<n<10M
task_categories:
- image-to-text
- image-feature-extraction
language:
- eng
tags:
- geospatial
- street-level-imagery
- landscape
- image-captioning
- photos
configs:
- config_name: photos
  data_files:
  - "data/wikimedia/*.parquet"
  - "data/flickr/*.parquet"
  - "data/inaturalist/*.parquet"
  - "data/iwildcam/*.parquet"
  - "data/mapillary/*.parquet"
  - "data/snapshotusa/*.parquet"
  - "data/wildlife_insights/*.parquet"
  - "data/wildobs/*.parquet"
  default: true
- config_name: flickr
  data_files: "data/flickr/*.parquet"
- config_name: inaturalist
  data_files: "data/inaturalist/*.parquet"
- config_name: iwildcam
  data_files: "data/iwildcam/*.parquet"
- config_name: mapillary
  data_files: "data/mapillary/*.parquet"
- config_name: snapshotusa
  data_files: "data/snapshotusa/*.parquet"
- config_name: wikimedia
  data_files: "data/wikimedia/*.parquet"
- config_name: wildlife_insights
  data_files: "data/wildlife_insights/*.parquet"
- config_name: wildobs
  data_files: "data/wildobs/*.parquet"
- config_name: index
  data_files: "index/*.parquet"
- config_name: embeddings
  data_files: "embeddings/*/*.parquet"
- config_name: scores
  data_files: "scores/*/*.parquet"
- config_name: flags
  data_files: "flags/*/*.parquet"
- config_name: polygons
  data_files: "polygons/*/*.parquet"
- config_name: captions_gemma4
  data_files: "captions/gemma4/*/*.parquet"
- config_name: captions_lfm3_vl
  data_files: "captions/lfm3_vl/*/*.parquet"
- config_name: caption_embeddings_gemma4
  data_files: "caption_embeddings/gemma4/*/*.parquet"
- config_name: caption_embeddings_lfm3_vl
  data_files: "caption_embeddings/lfm3_vl/*/*.parquet"
---
# PAMPA Photos


![Photo links from eight platforms are stored, deduplicated and capped per H3 cell; SigLIP2 embeds and scores each photo, Gemma 4 E4B and LFM3-VL-2B caption it, Harrier embeds the captions; every table is published here, joined on the photo.](assets/pipeline.svg)

*Figure: the pipeline, step by step. [How it was built](#how-it-was-built) gives the details of each step.*

[**Photos Explorer**](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer): browse the photos on a map
and their captions.

[**PAMPA Assessment**](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment):
how well the captions recover the habitat and land cover under each photo.

[**Code**](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos).

> **TL;DR.** 2 geotagged outdoor photos from eight platforms (Flickr, Mapillary, Wikimedia, an iNaturalist
> landscape subset and four camera-trap collections), each with its coordinates and license, a SigLIP2 image
> embedding, a landscape score, two independent captions (Gemma 4 E4B and LFM3-VL-2B) with their text embeddings,
> and per-photo quality flags.

| platform | links | stored | 360° flagged | words per caption, Gemma (median) | words per caption, LFM (median) |
|---|---:|---:|---:|---:|---:|
| flickr | 3 | 1 (33.3%) | 0 | 6 | 6 |
| kartaview | 1 | 1 (100.0%) | 0 | 2 | n/a |
| mapillary | 1 | 0 (0.0%) | 1 | n/a | n/a |
| **all** | 5 | 2 (40.0%) | 1 | 5 | 6 |

*Table: one row per platform, then all. The links and the photos stored, as counts, with the share stored, the 360° panoramas flagged, as a count, the median words per caption of each model.*

Of the 2 stored photos, 1 have an image embedding, 3 a Gemma caption and 2 an LFM caption. The captions hold 6 sentences: 3 by Gemma and 3 by LFM.
Statistics updated 2026-01-01.

Here is a world map of where the captioned photos are, all platforms pooled:

![Captioned photos per H3 cell, all platforms pooled](assets/maps/caption_counts.png)

*Figure: photos with at least one caption (Gemma, LFM or both, counted once) per [H3](https://h3geo.org) cell
(resolution 5, about 250 km²), all platforms pooled, on a log colour scale. Light grey: land with no captioned photo.*

The captioned photos are in 218,080 of these cells. 29% of them (2,576,496) are in cells where
[PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) places no sentence.

<details>
<summary>Per continent</summary>

The captioned photos of each continent:

| continent | photos |
|---|---:|
| Africa | 1 |
| Europe | 1 |
| **all** | 2 |

*Table: captioned photos per value of the `continent` column, from Natural Earth v5.1.2 (see [Photos](#photos)).*

</details>

## Quick start

Look at the photos of one platform with `datasets`, without downloading the rest:

```python
from datasets import load_dataset

photos = load_dataset("NoeFlandre/PAMPA-Photos", "mapillary", split="train", streaming=True)
first = next(iter(photos))
```

To choose photos, start from a small table and not from the photos. [Polars](https://pola.rs) downloads only the columns
you name. `index` says where each photo is and which file holds it:

```python
import polars as pl

base = "hf://datasets/NoeFlandre/PAMPA-Photos"
photo = ["platform", "photo_id"]  # joins every config

# The photos of one country
found = (
    pl.scan_parquet(f"{base}/index/*.parquet")
    .filter(pl.col("country") == "Portugal", pl.col("status") == "ok")
    .select(*photo, "shard")
    .collect()
)

# Their images, from the five files that hold the most of them
files = found["shard"].value_counts(sort=True).head(5)["shard"]
images = (
    pl.scan_parquet([f"{base}/data/{file}" for file in files])
    .join(found.lazy(), on=photo, how="semi")
    .collect()
)

# Their captions, for one platform
captions = (
    pl.scan_parquet(f"{base}/captions/gemma4/wikimedia/*.parquet")
    .select(*photo, "caption")
    .join(found.lazy(), on=photo, how="semi")
    .collect()
)

# Every photo that is not a 360° panorama
flat = pl.scan_parquet(f"{base}/flags/*/*.parquet").filter(~pl.col("is_360")).select(photo).collect()
```

The photos of a country are spread over most of the files of `data/`. All its images can take hundreds of GB to read.

## What is inside

Each config is one table, and every table joins on `platform` and `photo_id`:

| config | one row per | content |
|---|---|---|
| `photos` (default), or one platform: `flickr`, `mapillary`, `wikimedia`, `inaturalist`, ... | photo | the image, coordinates, date, license and source link |
| `captions_gemma4`, `captions_lfm3_vl` | photo | a one-paragraph English description, by each model |
| `caption_embeddings_gemma4`, `caption_embeddings_lfm3_vl` | caption | a Harrier text embedding, 1,024 numbers |
| `embeddings` | photo | a SigLIP2 image embedding, 768 numbers |
| `scores` | photo | the landscape score, from 0 to 1 |
| `flags` | photo | `is_360`, location artifacts and `caption_similarity` |
| `polygons` | photo and polygon | the [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) polygons that the photo was taken in |
| `index` | link | every link of the source table, stored or not, and why |

*Table: one row per config, with what one of its rows is and what it holds.*

`inaturalist` always means the landscape subset described below. `assets/` holds the figures of this card, one folder per kind (`maps/`, `mosaics/`, `charts/`),
`sources/inaturalist/` the upstream iNaturalist selection, and
`explorer/` the sample the
[Photos Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer) reads (README inside). The [STAC Collection](stac/collection.json) gives the area and dates of the stored
photos, so that Earth-observation catalogues and tools such as pystac-client can find them.


## Photos

The median size of a stored image, per platform (the summary table above gives the links and photos stored):

| platform | median size |
|---|---:|
| flickr | 2 KB |
| kartaview | 4 KB |
| mapillary | n/a |

*Table: one row per platform, with the median size of a stored image, in KB.*

Images are kept as downloaded (iNaturalist: the medium size, about 500 px). Coordinates, dates and licenses are
copied from the source table. `country` and `continent` are computed from the coordinates for every platform, with one pinned border set, namely the `ADMIN` and `CONTINENT` fields of
[Natural Earth](https://www.naturalearthdata.com) 1:10m admin 0 countries [v5.1.2](https://github.com/nvkelso/natural-earth-vector/tree/v5.1.2) (SHA-256 `239eec57ac17f100a11e2536cffc56752c318b50ae765b0918ff7aab4ce8f255`). A photo outside
every country takes the nearest one within 0.1°, and stays empty farther out at sea.

`url` is the photo's public page or file. For Mapillary, its page on mapillary.com (the signed image links that were downloaded, in `fetch_url`, have expired). For Wikimedia, its file on Wikimedia Commons from the [Google Landmarks Dataset v2](https://github.com/cvdfoundation/google-landmark) `train.csv`. The camera-trap platforms (iWildCam, Snapshot USA, Wildlife Insights, WildObs) publish no link per photo, so their `url` is empty.


<details>
<summary>Why some links have no photo</summary>

Every link of the index, by the outcome of its download:

| status | photos |
|---|---:|
| ok | 2 |
| http_404 | 1 |
| no_public_link_mapillary_key | 1 |
| not_attempted | 1 |

*Table: one row per download status, with its number of links. `ok` is a stored photo.*

</details>

### iNaturalist landscape subset

`inaturalist` holds the landscape selection (`contrast_ge_0_04`) of
[NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), copied
unchanged into [`sources/inaturalist/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/tree/main/sources/inaturalist)
(README inside): 0 photos, of which 0 are stored, 0 were refused by the host
(HTTP 404) and 0 were not downloaded. The source lists some photos twice, once per observation. The dataset keeps one row per photo.

iNaturalist is the only platform filtered by a landscape score before download. The source embedded up to 1,000 random
photos per H3 cell (resolution 5) from their 240 px image with SigLIP2, scored them with its own `score_contrast`
(three landscape prompts against eight specimen prompts), and kept those at 0.04 or above, at most the best 1,000 per
H3 cell. Its embeddings, and so its `score_landscape`, come from that 240 px image, not from the stored one as on the
other platforms. Every other platform keeps its photos whatever their landscape score.

The other iNaturalist photos that the source scored, and their embeddings, are in
the source dataset, and in this dataset up to tag [`v2.2`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/tree/v2.2).

## How it was built

1. **Links.** Public https photo links with coordinates from the PAMPA source photo table, deduplicated and
   capped per H3 cell.
2. **Download.** Each image is stored as it was served, with its row of the source table. The `index` keeps every
   link and why it has no photo.
3. **Image embedding and landscape score.** [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224)
   embeds each photo (length 1, so a dot product is a cosine). The landscape score compares it with one positive
   prompt and 23 negative ones (see below).
4. **Captions.** Two vision-language models describe each photo in one English paragraph: the kind of image
   (photo, drawing, map...), the main ground cover in front, then the rest of the scene.
5. **Caption embeddings.** [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeds each caption.
6. **Flags.** Checks on the image shape, the coordinates, the date and the two captions add the `flags` table.
   No photo is removed.

All model steps ran on [Grid'5000](https://www.grid5000.fr) GPUs. Every caption row keeps the prompt, model,
revision, sampling settings and token counts that produced it, and the code commit where it was recorded (3,491,216
Gemma rows from the first runs say `unknown`, and 6,301 `smoke`).

<details>
<summary>Caption models and settings</summary>

The two caption models and how they ran:

| | Gemma | LFM |
|---|---|---|
| config | `captions_gemma4` | `captions_lfm3_vl` |
| model | [google/gemma-4-E4B-it](https://huggingface.co/google/gemma-4-E4B-it), revision `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | [LiquidAI/LFM3-VL-2B](https://huggingface.co/LiquidAI/LFM3-VL-2B), revision `23387beda43c60310348e83e25f78f33c3140d3a` |
| serving | vLLM, bfloat16, 280 visual tokens per photo | vLLM 0.34.0, bfloat16, thinking off, 280 visual tokens per photo |
| new tokens | 1,024 | 1,024; the 311 captions cut there were generated again with 2,048, and 18 of them with 4,096 |
| sampling | temperature 1.0, top_p 0.95, top_k 64 (the model card's defaults), seed from the photo | temperature 0.1, top_k 50, repetition penalty 1.1 (the model card's defaults) |
| words per caption | 2 to 6 | 5 to 6 |

*Table: one column per caption model; the range of words is over all of its captions. The tables below give the means per platform.*


Gemma, per platform:

| platform | words, mean | characters, mean | sentences, mean | tokens, mean | cut at the budget |
|---|---:|---:|---:|---:|---:|
| flickr | 5.5 | 26.5 | 1.5 | 15 | 0 |
| kartaview | 2.0 | 6.0 | 0.0 | 30 | 1 |
| **all** | 4.3 | 19.7 | 1.0 | 20 | 1 |

*Table: Gemma captions, one row per platform, then all; words, characters, sentences and tokens per caption (means); the captions cut at their last token budget, as a count. The summary table gives the median words.*

LFM, per platform:

| platform | words, mean | characters, mean | sentences, mean | tokens, mean | cut at the budget |
|---|---:|---:|---:|---:|---:|
| flickr | 5.5 | 26.5 | 1.5 | 15 | 0 |
| **all** | 5.5 | 26.5 | 1.5 | 15 | 0 |

*Table: LFM captions, one row per platform, then all; words, characters, sentences and tokens per caption (means); the captions cut at their last token budget, as a count. The summary table gives the median words.*

Words are counted between spaces. A sentence ends with `.`, `!` or `?` before a capital letter, a quote or the end of
the caption. A caption that reached its token budget (`max_new_tokens`) has `finish_reason` `length`.

Caption embeddings: microsoft/harrier-oss-v1-0.6b, 1,024 numbers, last-token pooling, L2-normalised, float16,
computed behind the PAMPA Corpus instruction `Instruct: Identify the land use or land cover described`.

</details>

<details>
<summary>Landscape score</summary>

`score_landscape` is the positive probability ("a photo of a landscape") times one minus the largest of 23
negative probabilities (animals, plants and people close up, text, signs, maps, views from a car, blurred or dark
photos, indoor scenes, and similar). Each probability is sigmoid(scale × cosine + bias) with the model's scale and
bias; the negatives are standardised on a sample of 54,082 photos from the eight platforms (prompt set
`landscape-v3`). Most scores are very small. The thresholds below are the 25th, 50th, 75th, 90th, 95th and 99th
percentiles of each platform:

| platform | thresholds | at or above the 1st | at or above the 2nd | at or above the 3rd | at or above the 4th | at or above the 5th | at or above the 6th |
|---|---:|---:|---:|---:|---:|---:|---:|
| flickr | 0.05 / 0.1 / 0.2 / 0.3 / 0.4 / 0.5 | 3 | 2 | 2 | 1 | 1 | 0 |
| mapillary | 0.1 / 0.2 / 0.25 / 0.3 / 0.35 / 0.4 | 1 | 1 | 1 | 1 | 0 | 0 |

*Table: one row per platform; its six thresholds (scores from 0 to 1, the percentiles above); the photos at or above each threshold, as counts. Every stored photo is scored.*

Six random photos per score band, highest band on top, for
[Flickr](assets/mosaics/flickr.jpg), [Mapillary](assets/mosaics/mapillary.jpg),
[Wikimedia](assets/mosaics/wikimedia.jpg), [iNaturalist](assets/mosaics/inaturalist.jpg),
[WildObs](assets/mosaics/wildobs.jpg), [Wildlife Insights](assets/mosaics/wildlife_insights.jpg),
[iWildCam](assets/mosaics/iwildcam.jpg) and [Snapshot USA](assets/mosaics/snapshotusa.jpg).

</details>

## Flags

`flags` has one row per stored photo. Nothing is filtered out of the other configs: join on `platform` and
`photo_id` and keep what you need.

### 360° panoramas: `is_360`

A photo is a 360 when it is at least 400 px wide and twice as wide as high (2 photos), and its
left and right edges join like a full-turn picture: its `edge_score` (the difference between its two edge columns,
over the typical difference between neighbouring columns) is at most 4.00. That threshold is the 98th
percentile of the edge scores of Mapillary's 2:1 photos, which are its 360° captures, so no photo was labelled by
hand. One rule holds for every platform; a few unusual 2:1 pictures elsewhere (spectrograms, for one) may pass.

| platform | 2:1 candidates | share |
|---|---:|---:|
| mapillary | 2 | 50.00% |
| flickr | 0 | 0.00% |

*Table: one row per platform; the 2:1 candidates, as a count; the 360s' share of its stored photos. The summary table gives the 360s as a count.*

### Location artifacts

Each check reads only `lat`, `lon`, `captured_at` and the Gemma caption, never the image.

| flag | rule |
|---|---|
| `bad_location` | Null Island, a coordinate exactly 0, or a broken GPS track: two photos of one platform within 5 s that share one coordinate (within 0.002°) while the other moves more than 0.05° |
| `coarse_location` | both coordinates rounded to 2 decimals or fewer, or to whole arcminutes, or one a whole degree |
| `stacked_location` | 10 or more photos of the platform on exactly the same point (`pile`) |
| `at_sea` | more than 20 km from the Natural Earth 1:10m coast (`sea_km`) |
| `aircraft_view` | the caption says the photo was taken from an aircraft or above the clouds |
| `not_photo` | the caption says the image is a map, drawing, scan or other non-photograph |
| `bad_timestamp` | `captured_at` missing, unreadable, in the future, before the first photograph (1826), or a camera default date |

*Table: one row per location flag, with the rule that sets it.*

How many photos each flag marks:

| flag | photos | share |
|---|---:|---:|

*Table: one row per flag; the photos it marks, as a count and as a share of the photos it could check.*

iNaturalist dates have no time of day, so its photos get no track check. The two caption flags come from a list of
phrases: expect some misses and some false hits.

### Caption agreement: `caption_similarity`

We assess how alike the two captions are with the cosine of the photo's Gemma and LFM caption embeddings.

## Corpus polygons

`polygons` says in which polygons of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) (v5.4) each photo
was taken. It joins the photos and their captions with the sentences of the Corpus about the same place:
3 photos are in 2 polygons. About 95% of these photos are in a polygon that has a sentence.

- **A point is not a view.** It is where the camera stood: the photo can show something outside the polygon, or only a
  detail inside it. Most Wikimedia photos share their point with nine others or more (`stacked_location`), so it can be
  that of the landmark.
- **Small polygons are less sure.** A GPS point can be some metres off, and many polygons are single buildings.
  Filter on `area_m2`.
- **Several polygons per photo.** A photo in a pond of a park has a row for each, the smallest first.
- **Polygons over 100 km² are left out.** They are regions and countries, not places.

```python
import polars as pl

photos = "hf://datasets/NoeFlandre/PAMPA-Photos"
corpus = "hf://datasets/NoeFlandre/PAMPA-Corpus"

# The Wikimedia photos taken in a place of at most 1 km², with their captions and the land-use sentences of the
# English Wikivoyage about that place: one row per photo and sentence
links = pl.scan_parquet(f"{photos}/polygons/wikimedia/*.parquet").filter(pl.col("area_m2") <= 1e6)
captions = pl.scan_parquet(f"{photos}/captions/gemma4/wikimedia/*.parquet")
sentences = (
    pl.scan_parquet(f"{corpus}/data/wikivoyage/eng_Latn/*.parquet")
    .filter(pl.col("label_lfm25") == "yes")
    .explode("polygon_ids")
)
pairs = (
    links.join(sentences.select("text", polygon_id="polygon_ids"), on="polygon_id")
    .join(captions.select("platform", "photo_id", "caption"), on=["platform", "photo_id"])
    .select("platform", "photo_id", "polygon_id", "caption", "text")
    .collect()
)
```

## Results


### How alike are the two captions?

How alike the two captions of a photo are, against those of two random photos:

![Histogram of the cosine between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform](assets/charts/caption_similarity.png)

*Figure: histogram of the cosine (−1 to 1) between the Gemma and LFM caption embeddings of each photo, against random pairs of photos of the same platform, all platforms pooled. The purple lines are the two means, solid for the same photo and dashed for random pairs.*

Over 8,905,584 photos (all platforms pooled, revision `eb61d71`), the two captions of a photo
score 0.862 on average, against 0.726 for the captions of two random photos of the same
platform. Per platform:

| platform | mean | median | 5th percentile | random pairs, mean |
|---|---:|---:|---:|---:|
| inaturalist | 0.876 | 0.883 | 0.798 | 0.730 |
| snapshotusa | 0.872 | 0.879 | 0.790 | 0.785 |
| wikimedia | 0.868 | 0.875 | 0.783 | 0.700 |
| flickr | 0.867 | 0.875 | 0.775 | 0.683 |
| iwildcam | 0.864 | 0.870 | 0.786 | 0.786 |
| wildobs | 0.862 | 0.868 | 0.788 | 0.792 |
| wildlife_insights | 0.860 | 0.872 | 0.762 | 0.757 |
| mapillary | 0.847 | 0.853 | 0.752 | 0.760 |

*Table: one row per platform; the cosine of a photo's two caption embeddings (mean, median, 5th percentile) and of random pairs of photos of the same platform (mean).*


Where on the map the two captions agree most:

![Mean caption similarity per H3 cell (resolution 5, cells with at least 5 photos)](assets/maps/caption_similarity.png)

*Figure: the mean cosine of the two caption embeddings per H3 cell (resolution 5), cells with at least 5 photos.*

## Maps

For each platform we provide four maps from their stored photos:


| platform | photos per cell | photos, PCA | Gemma captions, PCA | LFM captions, PCA |
|---|---|---|---|---|
| Flickr | [map](assets/maps/photo_counts/flickr.png) | [map](assets/maps/photo_pca/flickr.png) | [map](assets/maps/caption_pca/gemma4/flickr.png) | [map](assets/maps/caption_pca/lfm3_vl/flickr.png) |
| Mapillary | [map](assets/maps/photo_counts/mapillary.png) | [map](assets/maps/photo_pca/mapillary.png) | [map](assets/maps/caption_pca/gemma4/mapillary.png) | [map](assets/maps/caption_pca/lfm3_vl/mapillary.png) |
| Wikimedia | [map](assets/maps/photo_counts/wikimedia.png) | [map](assets/maps/photo_pca/wikimedia.png) | [map](assets/maps/caption_pca/gemma4/wikimedia.png) | [map](assets/maps/caption_pca/lfm3_vl/wikimedia.png) |
| iNaturalist | [map](assets/maps/photo_counts/inaturalist.png) | [map](assets/maps/photo_pca/inaturalist.png) | [map](assets/maps/caption_pca/gemma4/inaturalist.png) | [map](assets/maps/caption_pca/lfm3_vl/inaturalist.png) |
| WildObs | [map](assets/maps/photo_counts/wildobs.png) | [map](assets/maps/photo_pca/wildobs.png) | [map](assets/maps/caption_pca/gemma4/wildobs.png) | [map](assets/maps/caption_pca/lfm3_vl/wildobs.png) |
| Wildlife Insights | [map](assets/maps/photo_counts/wildlife_insights.png) | [map](assets/maps/photo_pca/wildlife_insights.png) | [map](assets/maps/caption_pca/gemma4/wildlife_insights.png) | [map](assets/maps/caption_pca/lfm3_vl/wildlife_insights.png) |
| iWildCam | [map](assets/maps/photo_counts/iwildcam.png) | [map](assets/maps/photo_pca/iwildcam.png) | [map](assets/maps/caption_pca/gemma4/iwildcam.png) | [map](assets/maps/caption_pca/lfm3_vl/iwildcam.png) |
| Snapshot USA | [map](assets/maps/photo_counts/snapshotusa.png) | [map](assets/maps/photo_pca/snapshotusa.png) | [map](assets/maps/caption_pca/gemma4/snapshotusa.png) | [map](assets/maps/caption_pca/lfm3_vl/snapshotusa.png) |

*Table: one row per platform, a link to each of its four maps.*

The [Photos Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer) draws the same components
for any region.

## Columns

The columns of the configs:

| column | meaning |
|---|---|
| `platform`, `photo_id` | the photo on its platform; joins every config |
| `image` | the photo (Hugging Face `Image`); empty when its license does not allow sharing it |
| `lat`, `lon` | as in the source table |
| `country`, `continent` | from `lat` and `lon`, Natural Earth v5.1.2 (see [Photos](#photos)); empty at sea |
| `captured_at` | when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and Flickr the camera's local time (its `Z` is not a real time zone) |
| `license` | the license of the photo |
| `url`, `fetch_url` | public link of the photo (its page for Mapillary, empty for the camera traps), link downloaded |
| `status` | `ok`, or why there is no photo (`http_404`, ...) |
| `bytes` | size of the image |
| `caption`, `finish_reason`, `n_new_tokens` | captions: the paragraph, why it stopped, its length in tokens |
| `prompt_version`, `prompt_sha256` | captions: the name and the SHA-256 of the prompt |
| `model`, `model_revision` | captions: the caption model and its commit on the Hub |
| `code_commit` | captions: the commit of the code that wrote the caption, `unknown` or `smoke` for some of the first runs |
| `temperature`, `top_p`, `top_k`, `seed` | captions: the sampling settings |
| `image_budget`, `max_new_tokens` | captions: the visual tokens per photo, and the most tokens a caption could have |
| `generated_at` | captions: when the caption was written (UTC), in text |
| `vector` | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers |
| `score_landscape` | `scores`: the landscape score |
| `shard` | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried |
| `embedded` | `index`: whether the photo has an image embedding |
| `width`, `height`, `edge_score`, `is_360` | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama |
| `bad_location`, `coarse_location`, `stacked_location`, `at_sea`, `aircraft_view`, `not_photo`, `bad_timestamp` | `flags`: location artifacts |
| `sea_km`, `pile` | `flags`: distance to the coast in km (0 on land), photos of the platform on the same point |
| `caption_similarity` | `flags`: cosine of the photo's two caption embeddings |
| `polygon_id`, `area_m2` | `polygons`: a polygon of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) that the photo was taken in, for example `way/123`, and its area in m² |

*Table: one row per column or group of columns, with what it holds.*

## Considerations for using the data

- **Personal information.** Some photos show people, faces or licence plates, as the platforms published them. Do not use the photos to identify or profile individuals.
- **Uneven coverage.** Photos follow where people take and share them. For instance roads for Mapillary, sights for Flickr and
  Wikimedia, wildlife sites for the camera traps. The cap per H3 cell thins the densest places but cannot fill the empty ones.
- **Flagged, not removed.** Wrong coordinates and dates, 360° panoramas and non-photographs are flagged in `flags`
  and kept everywhere else (see [Flags](#flags)).
- **iNaturalist is selected differently.** Its photos were preselected by a separate pipeline, on a landscape score
  from a 240 px image (see [iNaturalist landscape subset](#inaturalist-landscape-subset)), while every other platform
  keeps its photos whatever their score. One selection for all platforms is future work ([#216](https://github.com/NoeFlandre/PAMPA/issues/216)).
- **Machine captions.** Both captions are written by models and nobody checked them. They can be wrong or invent
  details.

## License

Every photo keeps its own license, in `license`. Reuse a photo under its license and credit its author.

- **Images kept private.** The 0 stored photos whose license does not allow sharing them ("All Rights
  Reserved", "Do not reuse" or none, nearly all from Flickr) keep their row, embedding, captions, scores and flags
  here, but their `image` is empty.
- **NonCommercial and NoDerivatives.** 0 photos are under a NonCommercial (NC) Creative Commons license and
  0 under a NoDerivatives (ND) one. They may not be used for commercial purposes (NC), or shared once
  changed (ND). Check that your use, model training included, fits these terms.
- **Takedown.** To have a photo or its data removed, open a discussion on this repository.

<details>
<summary>Most common licenses</summary>

The licenses of the most stored photos:

| license | stored photos |
|---|---:|
| CC BY 2.0 | 2 |

*Table: one row per license, the most common first, with its number of stored photos; n/a where the source gives none.*

</details>

Code: [`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos)

## Changelog

Each Hub tag and its [code release](https://github.com/NoeFlandre/PAMPA/releases). From v4.0 on, each Hub tag has its own release, cut on the commit that built it; earlier rows name the release of the package's former repository, `PAMPA-Photos`, whose history is now part of PAMPA:

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v4.2 | 2026-12-27 | New table `polygons`: the polygons of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) v5.4 that each photo was taken in ([#710](https://github.com/NoeFlandre/PAMPA/issues/710)). In `flags`, `shard` has the same form as in the other tables, and 25 photos dated before the first photograph (1826) are now `bad_timestamp`. The card describes every column. Nothing else changes | [PR 711](https://github.com/NoeFlandre/PAMPA/pull/711) |
| v4.1.3 | 2026-12-20 | The dataset is renamed PAMPA Photos (names, links and citation), with the seven authors in the preprint order. The card gains a density map of the captioned photos (all platforms pooled), a hero diagram and the summary table with each per-platform number once. Maps use the shared PAMPA style and every figure is in the pampas green, on white. `explorer/` holds the Photos Explorer's sample, drawn at v4.1. The photo data is the same as in v4.1 | [`v3.0.0`](https://github.com/NoeFlandre/PAMPA/releases/tag/v3.0.0) |
| v4.1.2 | 2026-12-13 | Every map is drawn at H3 resolution 5 (about 250 km²), as in the other PAMPA datasets, instead of 4, at 400 dpi; a cell is drawn at full colour from 15 photos instead of 100, and the caption similarity map keeps cells with at least 5 photos instead of 10. The three maps of `sources/inaturalist/` are the upstream card's maps at resolution 5 | photos-v4.1.2 |
| v4.1.1 | 2026-12-13 | The landscape score mosaics have a public-facing header (the platform's name and a one-line subtitle) and band labels in powers of ten; they show the same photos as in v4.1 | photos-v4.1.1 |
| v4.1 | 2026-12-12 | Columns: `cluster_id`, `scene_id`, `origin` and `url_expires` are removed (leftovers of an earlier clustering and of signed links), `country` and `continent` are computed from the coordinates for every platform with Natural Earth v5.1.2 (iNaturalist had none), and `url` is a public link: the photo's page for Mapillary instead of `mapillary://<id>` or an expired signed link, Wikimedia Commons for Wikimedia, and empty for the camera traps instead of a path on its author's machine. Card: `edge_score` is filled only for the 360° candidates, the caption sampling settings are the model cards' defaults, the 280 visual tokens and 1,024-token budget were not tuned, and iNaturalist's different selection is a consideration; the landscape score section links the eight platforms' mosaics instead of showing Mapillary's; the summary is one row per platform; the 360° and location-flag evaluations of the Assessment predictions leave this card, as Assessment results. Files: `data/` holds one row per stored photo, without the 25,068 extra copies of 6,453 Flickr and Mapillary photos written into several shards and the 8,453 imageless rows of dead links (HTTP 404 or 410), which `index` keeps; `scores/` is one file per platform; `assets/` has one folder per kind of figure, and the caption PCA JSON reports are removed. The 4,985 photos never downloaded (3,424 iNaturalist `not_attempted`, 1,561 Mapillary `no_public_link_mapillary_key`) wait for a later version | photos-v4.1 |
| v4.0 | 2026-12-11 | One naming with the other PAMPA datasets ([#273](https://github.com/NoeFlandre/PAMPA/issues/273)): the vector column is `vector`, caption folders and configs use the model aliases (`gemma4`, `lfm3_vl`), the vector and score files name their model, revision and code commit in their footer, a root `CITATION.cff`; the photo data are unchanged. Card: the card metadata lists the photos' licenses, caption settings, a license table, the seven authors, the iNaturalist flags counted without orphan rows (2,187,097), and the 360° and location-flag evaluations scored on the published `flags` table by the Assessment package instead of the audit's frozen lists, whose loose scripts and reports under `meta/audits/` are removed | photos-v4.0 |
| v3.1 | 2026-12-10 | A "Considerations for using the data" section, how the iNaturalist subset was preselected, and the location-flag evaluation names the frozen audit lists it was scored on | v1.0.0 |
| v3.0 | 2026-12-10 | iNaturalist reads like the other platforms: `index`, `embeddings` and `scores` keep only the photos of the landscape subset, and the iNaturalist embeddings and scores use the shard packs | v1.0.0 |
| v2.2 | 2026-12-10 | A STAC Collection of the stored photos' area and dates, `stac/collection.json` | v1.0.0 |
| v2.1 | 2026-12-10 | An intro and a caption for every table and figure, a takedown contact and this changelog | v1.0.0 |
| v2.0 | 2026-12-08 | Images whose license does not allow sharing them are private: their row, embedding, captions, scores and flags stay here, their `image` is empty | v1.0.0 |

*Table: one row per Hub tag, newest first; dates are UTC, as YYYY-MM-DD.*

## Citation

```bibtex
@misc{flandre2026pampaphotos,
  author       = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  title        = {PAMPA Photos},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos}}
}
```
