# Tables

Every table that a config of [`NoeFlandre/PAMPA-Corpus`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) loads, with all its columns.
This page is generated from the package's `tables.py`.

## `sentences`

One row per sentence. Files: `data/*/*/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | The id of the sentence | any |
| `text` | string | no | The sentence | any |
| `language` | string | no | Language and script, for example `fra_Latn` | any |
| `source` | string | no | `website`, `osm_description`, `wikipedia` or `wikivoyage` | `website`, `osm_description`, `wikipedia`, `wikivoyage` |
| `polygon_ids` | list[string] | no | The polygons that the text is linked to, for example `way/123` | any |
| `region` | string | no | The Geofabrik extract of the first polygon, for example `afghanistan` | any |
| `country` | string | yes | The country and continent of `lat` and `lon`, from the [Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes the nearest one within 0.1°, and is empty farther out at sea | any |
| `continent` | string | yes | The country and continent of `lat` and `lon`, from the [Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes the nearest one within 0.1°, and is empty farther out at sea | `Africa`, `Antarctica`, `Asia`, `Europe`, `North America`, `Oceania`, `Seven seas (open ocean)`, `South America` |
| `lat` | float64 | no | The centre of the first polygon (WGS 84) | any |
| `lon` | float64 | no | The centre of the first polygon (WGS 84) | any |
| `name` | string | yes | The OSM `name` of the first polygon | any |
| `osm_tag` | string | yes | The main OSM tag of the first polygon, for example `landuse=forest` | any |
| `area_m2` | float64 | no | The area of the first polygon, in m² | any |
| `url` | string | no | The web page, the OSM object or the exact Wikipedia revision | any |
| `license` | string | no | `ODbL-1.0`, `CC-BY-SA-4.0` or `other` | `ODbL-1.0`, `CC-BY-SA-4.0`, `other` |
| `text_en` | string | yes | The sentence in English, null when not translated | any |
| `translation` | string | no | `original` (already English), `nllb` (translated) or `unsupported` | `original`, `nllb`, `unsupported` |
| `translation_language` | string | yes | The NLLB code of the source language, for example `fra_Latn` | any |
| `translation_flags` | list[string] | yes | The checks that the translation failed, for example `wrong_language` | `empty`, `repetition_loop`, `length_ratio_outlier`, `untranslated_copy`, `wrong_language`, `truncated`, `input_truncated` |
| `label_lfm25` | string | no | Whether the sentence describes land use, says each model: `yes`, `no`, or `failed` when it gave no usable answer. The same as `decision` in `labels/` | `yes`, `no`, `failed` |
| `label_gemma4` | string | no | Whether the sentence describes land use, says each model: `yes`, `no`, or `failed` when it gave no usable answer. The same as `decision` in `labels/` | `yes`, `no`, `failed` |
| `text_issue` | string | yes | Why the text is probably not about the place, null when nothing was found. The web page now shows: `gambling`, `takeover` (likely another owner), `spam` (adult, drugs, pharmacy or loans), `domain_notice` (for sale, parked or expired) or `hosting_notice` (suspended or empty site) | `gambling`, `takeover`, `spam`, `domain_notice`, `hosting_notice` |

## `labels_lfm25`

One row per sentence, with the label of LFM2.5. Files: `labels/lfm25/decisions.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | The `id` of the sentence | any |
| `text_sha256` | string | no | The SHA-256 of `text` | any |
| `decision` | string | no | `yes`, `no`, or `failed` when the model gave no usable answer | `yes`, `no`, `failed` |
| `failure` | string | yes | Why the answer is not usable. Null when it is usable, or when the model never labelled the sentence | `input_too_long`, `truncated`, `unclosed_think`, `empty`, `ambiguous`, `non_english_token`, `no_label` |
| `answer` | string | yes | `reasoned` (after thinking) or `direct`, null when `failed` | `reasoned`, `direct` |

## `labels_gemma4`

One row per sentence, with the label of Gemma. Files: `labels/gemma4/decisions.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | The `id` of the sentence | any |
| `text_sha256` | string | no | The SHA-256 of `text` | any |
| `decision` | string | no | `yes`, `no`, or `failed` when the model gave no usable answer | `yes`, `no`, `failed` |
| `failure` | string | yes | Why the answer is not usable. Null when it is usable, or when the model never labelled the sentence | `input_too_long`, `truncated`, `unclosed_think`, `empty`, `ambiguous`, `non_english_token`, `no_label` |
| `answer` | string | yes | `reasoned` (after thinking) or `direct`, null when `failed` | `reasoned`, `direct` |

## `shapes`

One row per polygon. Files: `polygons/shapes/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `polygon_id` | string | no | The polygon, for example `way/123` | any |
| `osm_type` | string | no | The type of the OpenStreetMap object | `way`, `relation` |
| `osm_id` | int64 | no | The number of the OpenStreetMap object | any |
| `name` | string | yes | The OSM `name` of the polygon | any |
| `osm_tag` | string | yes | The main OSM tag of the polygon, for example `landuse=forest` | any |
| `region` | string | no | The Geofabrik extract of the polygon, for example `afghanistan` | any |
| `country` | string | yes | The country and continent of `lat` and `lon`, from the [Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes the nearest one within 0.1°, and is empty farther out at sea | any |
| `continent` | string | yes | The country and continent of `lat` and `lon`, from the [Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes the nearest one within 0.1°, and is empty farther out at sea | `Africa`, `Antarctica`, `Asia`, `Europe`, `North America`, `Oceania`, `Seven seas (open ocean)`, `South America` |
| `lat` | float64 | no | The centre of the polygon (WGS 84) | any |
| `lon` | float64 | no | The centre of the polygon (WGS 84) | any |
| `area_m2` | float64 | no | The area of the polygon, in m² | any |
| `geometry` | binary | no | The shape, as WKB (GeoParquet, WGS 84) | any |

## `embeddings`

One row per distinct text of the sentences that at least one model labelled relevant. Files: `embeddings/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `text_sha256` | string | no | The SHA-256 of `text` | any |
| `region` | string | no | The region of the text, as in `sentences`, or `several` when it is written in more than one. The rows are sorted by it, `several` first | any |
| `vector` | list[float16, 1024] | no | The embedding of the text, of length 1 | any |

## `eunis`

One row per polygon, with its EUNIS classes. Files: `polygons/eunis/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `polygon_id` | string | no | The `polygon_id` of `shapes` | any |
| `overlaps_raster` | bool | no | Whether the bounding box of the polygon touches the map | any |
| `eunis_code` | list[uint16] | yes | The EUNIS codes in the polygon | any |
| `eunis_shares` | list[float64] | yes | The share of each code, in the same order | any |
| `max_eunis_share_code` | uint16 | yes | The code with the largest share | any |
| `max_eunis_share_label` | string | yes | The name of that code | any |
| `label_method` | string | yes | `polygon` (the pixels inside it) or `centroid` (the pixel under its centre, when no pixel centre is inside) | `polygon`, `centroid` |
| `unlabelled_reason` | string | yes | Why the polygon has no label, else null | `bounding_box_no_overlap`, `centroid_outside_raster`, `nodata`, `all_nodata` |

## `worldcover`

One row per polygon, with its ESA WorldCover classes. Files: `polygons/worldcover/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `polygon_id` | string | no | The `polygon_id` of `shapes` | any |
| `overlaps_raster` | bool | no | Whether the bounding box of the polygon touches the map | any |
| `worldcover_code` | list[uint16] | yes | The ESA WorldCover codes in the polygon | any |
| `worldcover_shares` | list[float64] | yes | The share of each code, in the same order | any |
| `max_worldcover_share_code` | uint16 | yes | The code with the largest share | any |
| `max_worldcover_share_label` | string | yes | The name of that code | any |
| `label_method` | string | yes | `polygon` (the pixels inside it) or `centroid` (the pixel under its centre, when no pixel centre is inside) | `polygon`, `centroid` |
| `unlabelled_reason` | string | yes | Why the polygon has no label, else null | `bounding_box_no_overlap`, `centroid_outside_raster`, `nodata`, `all_nodata` |

## `embeddings_en`

One row per distinct English translation of those sentences. Files: `embeddings_en/*.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `text_en_sha256` | string | no | The SHA-256 of `text_en` | any |
| `region` | string | no | The region of the text, as in `sentences`, or `several` when it is written in more than one. The rows are sorted by it, `several` first | any |
| `vector` | list[float16, 1024] | no | The embedding of the translation, of length 1 | any |
