# Column vocabulary

The PAMPA datasets (Corpus, geotagged photos, Corpus Assessment) name the same things the same way, so tables
join without a mapping. A new table uses these names. An existing table that differs is renamed at its dataset's
next major release, and the renames are listed in the card's changelog. Each package's `tables.py`
(`pampa_common.tables`) describes its tables, and its Tables page lists every column.

| Concept | Column | Type | Not |
|---|---|---|---|
| Latitude, longitude (WGS 84, degrees) | `lat`, `lon` | float64 | `latitude`, `longitude` |
| Row identifier | `id` (Corpus sentence), `platform` + `photo_id` (photo) | string | |
| Where a row comes from | `source` (Corpus: `website`, `osm_description`, …), `platform` (photos: `flickr`, `mapillary`, …) | string | |
| Region | `region` (Geofabrik extract), `country`, `continent` (Natural Earth names, from `lat` and `lon` with `pampa_common.countries`) | string | |
| Language | `language` (ISO 639-3 + script, e.g. `fra_Latn`) | string | `lang`, `corpus_lang` |
| Licence of a row | `license` (SPDX id) | string | `licence` |
| An embedding | `vector` | list of float | `embedding` |
| Key of a text's embedding | `text_sha256` | string | |
| Model that made a value | `model` (Hub repo id), `model_revision` (commit) | string | `model_repo`, `llm`, `llm_revision` |
| Prompt of that model | `prompt_version`, `prompt_sha256` | string | |
| Code that made a value | `code_commit` | string | |
| Dataset a value was read from | `source_dataset`, `source_revision` | string | |

## Files

- Every table a viewer config reads: `<folder>/train-NNNNN-of-MMMMM.parquet`, the Hub's own shard naming
  (`pampa_common.layout.shard_file`). The photo tables keep a `shard` column that names the image shard each row
  points back to.
- Times are `timestamp[us, UTC]`, text is `large_string`.
- A derived table (embeddings, labels, captions, scores, flags) says in its Parquet footer what made it: `model`,
  `model_revision` (a commit, never a branch or tag) and `code_commit` (the code that wrote the file), then keys of
  its own such as `prompt_sha256` (`pampa_common.layout.provenance`).
- A folder that is not a viewer config (`benchmarks/`, `explorer/`) has its own `README.md`.

## Model aliases

One short alias per model, in folder names, config names and the `captioner` column. Each card lists them with the
model's Hub id and commit.

| Alias | Model | Used for |
|---|---|---|
| `gemma4` | `google/gemma-4-E4B-it` | Corpus relevance labels, photo captions |
| `lfm25` | `LiquidAI/LFM2.5-2.6B` | Corpus relevance labels |
| `lfm3_vl` | `LiquidAI/LFM3-VL-2B` | photo captions |

## Dataset cards

- Config names are snake_case.
- The YAML header is in block style, `language` is ISO 639-3, and `license` lists every licence the rows carry.
- Every dataset has `CITATION.cff` and `stac/collection.json` at its root.

## Frozen copies

Copies kept file for file as their upstream published them keep the upstream names, such as `sources/inaturalist/` of the
photos (`latitude`, `longitude`). So does `benchmarks/translation/` of the Corpus (`model_repo`, `corpus_lang`).
