# Tables

Every table that a config of [`NoeFlandre/PAMPA-Assessment`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) loads, with all its columns.
This page is generated from the package's `tables.py`.

## `results`

One row per pool, method, k and level. Files: `results/metrics.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `task` | string | no | The map that gives the true classes: `eunis` or `worldcover` | `eunis`, `worldcover` |
| `unit` | string | no | What the text is: `sentences` (a corpus sentence) or `photos` (a photo caption) | `sentences`, `photos` |
| `pool` | string | yes | The group of sentences: `yes` or `no` (labelled as describing land use or not), `translated` (not in `llm_predictions`), or `matched` (English, from the same cells as the translated ones). Null for captions | `yes`, `no`, `translated`, `matched` |
| `labelling_round` | string | yes | The labelling round of the sentences in the corpus. Null for captions | `lfm25-dspark-p2fb4856`, `gemma4-e4b-p2fb4856` |
| `captioner` | string | yes | The model that wrote the captions, `gemma4` or `lfm3_vl`. Null for sentences | `gemma4`, `lfm3_vl` |
| `source_dataset` | string | no | The dataset the texts come from. `GeoReSeT-Corpus` and `GeoReSeT-geotagged-photos` are the former names of `PAMPA-Corpus` and `PAMPA-Photos` | any |
| `source_revision` | string | no | The commit of that dataset | any |
| `model` | string | no | The language model, or the embedding model of the nearest neighbours, and its commit | any |
| `model_revision` | string | no | The language model, or the embedding model of the nearest neighbours, and its commit | any |
| `method` | string | no | The language model, or the nearest neighbours of each text or of each place | `llm`, `knn`, `knn_places` |
| `k` | int64 | yes | The number of neighbours. Null for the language model | any |
| `level` | int64 | no | The level of the classes, 1 is the broadest | any |
| `texts` | int64 | no | The texts scored | any |
| `micro_f1` | float64 | no | The micro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `micro_f1_low` | float64 | no | The micro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `micro_f1_high` | float64 | no | The micro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `macro_f1` | float64 | no | The macro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `macro_f1_low` | float64 | no | The macro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `macro_f1_high` | float64 | no | The macro F1 of the method (0 to 1), and its 95% bootstrap interval | any |
| `baseline` | string | no | The class the baseline always answers | any |
| `baseline_micro_f1` | float64 | no | The micro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `baseline_micro_f1_low` | float64 | no | The micro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `baseline_micro_f1_high` | float64 | no | The micro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `baseline_macro_f1` | float64 | no | The macro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `baseline_macro_f1_low` | float64 | no | The macro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `baseline_macro_f1_high` | float64 | no | The macro F1 of the baseline (0 to 1), and its 95% bootstrap interval | any |
| `labels` | int64 | no | The classes that the macro F1 averages | any |

## `captioners`

One row per map, method, level and metric: both captioners on the same test photos. Files: `results/captioners.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `task` | string | no | The map that gives the true classes: `eunis` or `worldcover` | `eunis`, `worldcover` |
| `method` | string | no | The language model, or the nearest neighbours of each caption | `llm`, `knn` |
| `k` | int64 | yes | The number of neighbours. Null for the language model | any |
| `level` | int64 | no | The level of the classes, 1 is the broadest | any |
| `metric` | string | no | The score of the row, a micro or a macro F1 | `micro_f1`, `macro_f1` |
| `texts` | int64 | no | The photos scored | any |
| `gemma4` | float64 | no | The score of the captions of each captioner (0 to 1) | any |
| `lfm3_vl` | float64 | no | The score of the captions of each captioner (0 to 1) | any |
| `gap` | float64 | no | `gemma4` minus `lfm3_vl`, and its 95% interval from resamples of the same photos | any |
| `gap_low` | float64 | no | `gemma4` minus `lfm3_vl`, and its 95% interval from resamples of the same photos | any |
| `gap_high` | float64 | no | `gemma4` minus `lfm3_vl`, and its 95% interval from resamples of the same photos | any |

## `sources`

The held-out sentences on land use scored per source: one row per pool, mix, source and method. Files: `results/sources.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `task` | string | no | The map that gives the true classes: `eunis` or `worldcover` | `eunis`, `worldcover` |
| `pool` | string | yes | The group of sentences: `yes` or `no` (labelled as describing land use or not), `translated` (not in `llm_predictions`), or `matched` (English, from the same cells as the translated ones). Null for captions | `yes`, `no`, `translated`, `matched` |
| `labelling_round` | string | yes | The labelling round of the sentences in the corpus. Null for captions | `lfm25-dspark-p2fb4856`, `gemma4-e4b-p2fb4856` |
| `source_dataset` | string | no | The dataset the texts come from. `GeoReSeT-Corpus` and `GeoReSeT-geotagged-photos` are the former names of `PAMPA-Corpus` and `PAMPA-Photos` | any |
| `source_revision` | string | no | The commit of that dataset | any |
| `mix` | string | no | `sampled`: the texts as they are. `same`: weighted so that the three large sources have the same mix of classes | `sampled`, `same` |
| `source` | string | no | The source of the texts, or `all` of them | `all`, `wikipedia`, `website`, `osm_description`, `wikivoyage` |
| `training_texts` | int64 | no | The texts of that source among which the neighbours are found. A text takes its neighbours from every source | any |
| `method` | string | no | The most common class of the texts, the neighbours by location only, the neighbours by text, or the language model | `majority`, `location`, `knn`, `llm` |
| `k` | int64 | yes | The number of neighbours. Null without neighbours | any |
| `level` | int64 | no | The level of the classes, 1 is the broadest | any |
| `texts` | int64 | no | The texts scored | any |
| `texts_weighted` | int64 | no | Those with a weight above 0 | any |
| `micro_f1` | float64 | no | The micro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `micro_f1_low` | float64 | no | The micro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `micro_f1_high` | float64 | no | The micro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `macro_f1` | float64 | no | The macro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `macro_f1_low` | float64 | no | The macro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `macro_f1_high` | float64 | no | The macro F1 of the method (0 to 1), and its 95% interval, from resamples of the test regions | any |
| `micro_f1_gap` | float64 | yes | The micro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |
| `micro_f1_gap_low` | float64 | yes | The micro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |
| `micro_f1_gap_high` | float64 | yes | The micro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |
| `macro_f1_gap` | float64 | yes | The macro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |
| `macro_f1_gap_low` | float64 | yes | The macro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |
| `macro_f1_gap_high` | float64 | yes | The macro F1 of the source minus that of Wikipedia, same mix and method, and its 95% interval. Null for Wikipedia, Wikivoyage and `all` | any |

## `text_sources`

One row per text of the pools of sentences on land use, with its source. Files: `results/text_sources.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | The `id` of the text | any |
| `source` | string | no | Its source, the first folder of its path in the corpus | `wikipedia`, `website`, `osm_description`, `wikivoyage` |

## `llm_predictions`

One row per text, with the answer of the language model. Files: `*/photos/*/llm/predictions.parquet`, `*/sentences/yes/*/llm/predictions.parquet`, `*/sentences/no/*/llm/predictions.parquet`, `*/sentences/matched/*/llm/predictions.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `id` | string | no | Id of the text in its source: the sentence, or `<platform>/<photo_id>` for a caption | any |
| `text` | string | no | The text given to the model: a sentence or a photo caption | any |
| `region` | string | no | Region of the source corpus, or the platform of the photo | any |
| `polygon_id` | string | no | OpenStreetMap polygon the sentence describes, by its id in the Corpus since `v5.0`. For a caption, the same as `id` | any |
| `cell` | string | no | H3 cell (resolution 5) used for sampling | any |
| `lat` | float64 | no | Latitude of the place | any |
| `lon` | float64 | no | Longitude of the place | any |
| `round` | int64 | no | Sampling round of the text in its cell | any |
| `position` | int64 | no | Position in the sampling order (0 to 99,999) | any |
| `gold_codes` | list[int64] | no | True classes, as codes of the EUNIS or WorldCover map | any |
| `gold_identifiers` | list[string] | no | True classes, as EUNIS or WorldCover identifiers | any |
| `raw_output` | string | no | Full model answer | any |
| `finish_reason` | string | no | `stop` (answer ended) or `length` (cut at the token limit) | `stop`, `length` |
| `predicted` | list[string] | no | Classes the model named that exist in the list | any |
| `invalid` | list[string] | no | Names the model gave that are not in the list | any |
| `parse_error` | string | no | Empty, `truncated` or `no_final_line` | empty text, `truncated`, `no_final_line` |
| `prompt_version` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `model` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `model_revision` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `source_revision` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `seed` | int64 | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `engine` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `gpu` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `created_at` | string | no | Run details: prompt, model, source, seed, engine, GPU, time | any |
| `task` | string | no | The map that gives the true classes: `eunis` or `worldcover` | `eunis`, `worldcover` |
| `unit` | string | no | What the text is: `sentences` (a corpus sentence) or `photos` (a photo caption) | `sentences`, `photos` |
| `pool` | string | yes | The group of sentences: `yes` or `no` (labelled as describing land use or not), `translated` (not in `llm_predictions`), or `matched` (English, from the same cells as the translated ones). Null for captions | `yes`, `no`, `translated`, `matched` |
| `labelling_round` | string | yes | The labelling round of the sentences in the corpus. Null for captions | `lfm25-dspark-p2fb4856`, `gemma4-e4b-p2fb4856` |
| `captioner` | string | yes | The model that wrote the captions, `gemma4` or `lfm3_vl`. Null for sentences | `gemma4`, `lfm3_vl` |
| `source_dataset` | string | no | The dataset the texts come from. `GeoReSeT-Corpus` and `GeoReSeT-geotagged-photos` are the former names of `PAMPA-Corpus` and `PAMPA-Photos` | any |

## `knn_predictions`

One row per text and k, with the classes of its nearest neighbours. Files: `*/photos/*/knn/predictions.parquet`, `*/sentences/*/*/knn/predictions.parquet`.

| Column | Type | Can be empty | Meaning | Allowed values |
|---|---|---|---|---|
| `task` | string | no | The map that gives the true classes: `eunis` or `worldcover` | `eunis`, `worldcover` |
| `unit` | string | no | What the text is: `sentences` (a corpus sentence) or `photos` (a photo caption) | `sentences`, `photos` |
| `pool` | string | yes | The group of sentences: `yes` or `no` (labelled as describing land use or not), `translated` (not in `llm_predictions`), or `matched` (English, from the same cells as the translated ones). Null for captions | `yes`, `no`, `translated`, `matched` |
| `labelling_round` | string | yes | The labelling round of the sentences in the corpus. Null for captions | `lfm25-dspark-p2fb4856`, `gemma4-e4b-p2fb4856` |
| `captioner` | string | yes | The model that wrote the captions, `gemma4` or `lfm3_vl`. Null for sentences | `gemma4`, `lfm3_vl` |
| `source_dataset` | string | no | The dataset the texts come from. `GeoReSeT-Corpus` and `GeoReSeT-geotagged-photos` are the former names of `PAMPA-Corpus` and `PAMPA-Photos` | any |
| `source_revision` | string | no | The commit of that dataset | any |
| `model` | string | no | The language model, or the embedding model of the nearest neighbours, and its commit | any |
| `model_revision` | string | no | The language model, or the embedding model of the nearest neighbours, and its commit | any |
| `id` | string | no | The `id` of the text | any |
| `k` | int64 | no | The number of neighbours | any |
| `gold_identifiers` | list[string] | no | The true classes | any |
| `predicted` | list[string] | no | The classes the neighbours vote for | any |
