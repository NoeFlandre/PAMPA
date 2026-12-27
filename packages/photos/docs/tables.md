# Tables

Every table that a config of [`NoeFlandre/PAMPA-Photos`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) loads, with all its columns.
This page is generated from the package's `tables.py`.

## `photos`

One row per photo that was downloaded, or that its host refused. Files: `data/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `image` | struct[bytes: binary, path: string] | yes | the photo (Hugging Face `Image`); empty when its license does not allow sharing it | any |
| `lat` | float64 | no | as in the source table | any |
| `lon` | float64 | no | as in the source table | any |
| `country` | string | yes | from `lat` and `lon`, Natural Earth v5.1.2 (see Photos); empty at sea | any |
| `continent` | string | yes | from `lat` and `lon`, Natural Earth v5.1.2 (see Photos); empty at sea | `Africa`, `Antarctica`, `Asia`, `Europe`, `North America`, `Oceania`, `Seven seas (open ocean)`, `South America` |
| `captured_at` | string | yes | when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and Flickr the camera's local time (its `Z` is not a real time zone) | any |
| `license` | string | no | the license of the photo | any |
| `url` | string | yes | public link of the photo (its page for Mapillary, empty for the camera traps), link downloaded | any |
| `fetch_url` | string | yes | public link of the photo (its page for Mapillary, empty for the camera traps), link downloaded | any |
| `status` | string | no | `ok`, or why there is no photo (`http_404`, ...) | any |
| `bytes` | int64 | no | size of the image | any |

## `index`

One row per link of the source table, with a photo or not. Files: `index/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `lat` | float64 | no | as in the source table | any |
| `lon` | float64 | no | as in the source table | any |
| `country` | string | yes | from `lat` and `lon`, Natural Earth v5.1.2 (see Photos); empty at sea | any |
| `continent` | string | yes | from `lat` and `lon`, Natural Earth v5.1.2 (see Photos); empty at sea | `Africa`, `Antarctica`, `Asia`, `Europe`, `North America`, `Oceania`, `Seven seas (open ocean)`, `South America` |
| `captured_at` | string | yes | when the photo was taken, as its platform gives it, in text: iNaturalist gives the date only, and Flickr the camera's local time (its `Z` is not a real time zone) | any |
| `license` | string | no | the license of the photo | any |
| `url` | string | yes | public link of the photo, as in `photos` | any |
| `status` | string | no | `ok`, or why there is no photo (`http_404`, ...) | any |
| `bytes` | int64 | no | size of the image | any |
| `shard` | string | yes | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |
| `embedded` | bool | no | `index`: whether the photo has an image embedding | any |

## `embeddings`

One row per photo, with its SigLIP2 embedding. Files: `embeddings/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `vector` | list[float16, 768] | no | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `scores`

One row per photo. Files: `scores/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `score_landscape` | float64 | no | `scores`: the landscape score | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `flags`

One row per photo. Files: `flags/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |
| `width` | int32 | no | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama | any |
| `height` | int32 | no | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama | any |
| `edge_score` | float64 | yes | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama | any |
| `is_360` | bool | no | `flags`: image size, how well its edges join (filled only for the 360° candidates, photos at least 400 px wide and twice as wide as high; empty otherwise), 360° panorama | any |
| `bad_location` | bool | no | `flags`: location artifacts | any |
| `coarse_location` | bool | no | `flags`: location artifacts | any |
| `stacked_location` | bool | no | `flags`: location artifacts | any |
| `at_sea` | bool | no | `flags`: location artifacts | any |
| `aircraft_view` | bool | no | `flags`: location artifacts | any |
| `not_photo` | bool | no | `flags`: location artifacts | any |
| `bad_timestamp` | bool | no | `flags`: location artifacts | any |
| `sea_km` | float64 | no | `flags`: distance to the coast in km (0 on land), photos of the platform on the same point | any |
| `pile` | int32 | no | `flags`: distance to the coast in km (0 on land), photos of the platform on the same point | any |
| `caption_similarity` | float32 | no | `flags`: cosine of the photo's two caption embeddings | any |

## `polygons`

One row per photo and Corpus polygon that holds its point, of at most 100 km². Files: `polygons/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `polygon_id` | string | no | `polygons`: a polygon of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) that the photo was taken in, for example `way/123`, and its area in m² | any |
| `area_m2` | float64 | no | `polygons`: a polygon of [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) that the photo was taken in, for example `way/123`, and its area in m² | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `captions_gemma4`

One row per photo, with the caption of Gemma 4 E4B. Files: `captions/gemma4/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `caption` | string | no | captions: the paragraph, why it stopped, its length in tokens | any |
| `finish_reason` | string | no | captions: the paragraph, why it stopped, its length in tokens | `stop`, `length` |
| `n_new_tokens` | int32 | no | captions: the paragraph, why it stopped, its length in tokens | any |
| `prompt_version` | string | no | captions: the name and the SHA-256 of the prompt | any |
| `prompt_sha256` | string | no | captions: the name and the SHA-256 of the prompt | any |
| `model` | string | no | captions: the caption model and its commit on the Hub | any |
| `model_revision` | string | no | captions: the caption model and its commit on the Hub | any |
| `code_commit` | string | no | captions: the commit of the code that wrote the caption, `unknown` or `smoke` for some of the first runs | any |
| `temperature` | float64 | no | captions: the sampling settings | any |
| `top_p` | float64 | no | captions: the sampling settings | any |
| `top_k` | int32 | no | captions: the sampling settings | any |
| `seed` | int64 | no | captions: the sampling settings | any |
| `image_budget` | int32 | no | captions: the visual tokens per photo, and the most tokens a caption could have | any |
| `max_new_tokens` | int32 | no | captions: the visual tokens per photo, and the most tokens a caption could have | any |
| `generated_at` | string | no | captions: when the caption was written (UTC), in text | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `captions_lfm3_vl`

One row per photo, with the caption of LFM3-VL-2B. Files: `captions/lfm3_vl/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `caption` | string | no | captions: the paragraph, why it stopped, its length in tokens | any |
| `finish_reason` | string | no | captions: the paragraph, why it stopped, its length in tokens | `stop`, `length` |
| `n_new_tokens` | int32 | no | captions: the paragraph, why it stopped, its length in tokens | any |
| `prompt_version` | string | no | captions: the name and the SHA-256 of the prompt | any |
| `prompt_sha256` | string | no | captions: the name and the SHA-256 of the prompt | any |
| `model` | string | no | captions: the caption model and its commit on the Hub | any |
| `model_revision` | string | no | captions: the caption model and its commit on the Hub | any |
| `code_commit` | string | no | captions: the commit of the code that wrote the caption, `unknown` or `smoke` for some of the first runs | any |
| `temperature` | float64 | no | captions: the sampling settings | any |
| `top_p` | float64 | no | captions: the sampling settings | any |
| `top_k` | int32 | no | captions: the sampling settings | any |
| `seed` | int64 | no | captions: the sampling settings | any |
| `image_budget` | int32 | no | captions: the visual tokens per photo, and the most tokens a caption could have | any |
| `max_new_tokens` | int32 | no | captions: the visual tokens per photo, and the most tokens a caption could have | any |
| `generated_at` | string | no | captions: when the caption was written (UTC), in text | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `caption_embeddings_gemma4`

One row per caption of Gemma 4 E4B, with its Harrier embedding. Files: `caption_embeddings/gemma4/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `vector` | list[float16, 1024] | no | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |

## `caption_embeddings_lfm3_vl`

One row per caption of LFM3-VL-2B, with its Harrier embedding. Files: `caption_embeddings/lfm3_vl/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `platform` | string | no | the photo on its platform; joins every config | `flickr`, `inaturalist`, `iwildcam`, `mapillary`, `snapshotusa`, `wikimedia`, `wildlife_insights`, `wildobs` |
| `photo_id` | string | no | the photo on its platform; joins every config | any |
| `vector` | list[float16, 1024] | no | `embeddings`: 768 numbers; caption embeddings: 1,024 numbers | any |
| `shard` | string | no | every config but `photos`: the file of the photo in `data/`. In `index`, empty for the links never tried | any |
