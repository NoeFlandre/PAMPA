---
license:
- odbl
- cc-by-sa-4.0
- other
- cc0-1.0
- cc-by-2.0
- cc-by-4.0
pretty_name: PAMPA Corpus
language:
- fra
task_categories:
- text-classification
tags:
- openstreetmap
- land-use
- land-cover
- geospatial
- multilingual
size_categories:
- "n<1K"
configs:
- config_name: sentences
  data_files:
  - split: train
    path:
    - "data/wikipedia/*/*.parquet"
    - "data/wikivoyage/*/*.parquet"
    - "data/website/*/*.parquet"
    - "data/osm_description/*/*.parquet"
  default: true
- config_name: labels_lfm25
  data_files:
  - split: train
    path: labels/lfm25/decisions.parquet
- config_name: labels_gemma4
  data_files:
  - split: train
    path: labels/gemma4/decisions.parquet
- config_name: shapes
  data_files:
  - split: train
    path: "polygons/shapes/*.parquet"
- config_name: embeddings
  data_files:
  - split: train
    path: "embeddings/*.parquet"
- config_name: eunis
  data_files:
  - split: train
    path: "polygons/eunis/*.parquet"
- config_name: worldcover
  data_files:
  - split: train
    path: "polygons/worldcover/*.parquet"
- config_name: embeddings_en
  data_files:
  - split: train
    path: "embeddings_en/*.parquet"
---

# PAMPA Corpus

**10 sentences in 1 languages about 3 places of OpenStreetMap.** Each sentence has its place, its language and two land-use labels. 7 sentences have an English translation, and 3 are in English already.

The corpus in one picture:

![How the corpus is made. OpenStreetMap polygons link to websites, description tags and Wikipedia or Wikivoyage articles. Their text is split into sentences in 1 languages. LFM2.5 and Gemma label each sentence for land use. NLLB translates it to English. Harrier embeds the relevant sentences. The corpus is on the Hub, each sentence with its polygon.](assets/pipeline.svg)

*Figure: how the corpus is made, from OpenStreetMap polygons to labelled sentences.*

## What is it?

PAMPA Corpus links text to places on Earth. Each row is one sentence about one OpenStreetMap polygon, for example a park, a farm or a lake. The text comes from four sources:

* `website`: the web page in the polygon's `website` tag.
* `osm_description`: the polygon's `description` tag.
* `wikipedia` and `wikivoyage`: the articles linked by the polygon's `wikidata` tag.

Two LLMs read each sentence and answer one question: does it describe land use, land cover or a landscape that a satellite can see?

* [**Corpus Explorer**](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer): see the sentences on a map, read them and search them.
* [**PAMPA Assessment**](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment): find out how well models get the habitat and land cover of a place from its sentences.

Here is a worldmap of the geographic locations covered by the text, regardless of the labels:

![Sentences per H3 cell](assets/map.png)

*Figure: sentences per [H3](https://h3geo.org) cell of about 250 km², on a log colour scale.*

The sentences are in 113,773 of these cells. 29% of the captioned photos of [PAMPA Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) are in cells where no sentence is placed.

<details>
<summary>Maps per source and of the relevant sentences</summary>

The sentences of each source:

![Website sentences per H3 cell](assets/map_website.png)
![OSM description sentences per H3 cell](assets/map_description.png)
![Wikipedia and Wikivoyage sentences per H3 cell](assets/map_wikimedia.png)

*Figure: from top to bottom, `website`, `osm_description`, then `wikipedia` and `wikivoyage`. Grey shows land with no sentence.*

The sentences that LFM2.5 labelled relevant:

![Sentences labelled relevant per H3 cell](assets/map_landuse.png)

*Figure: sentences with the decision `yes`. Grey shows land with no sentence.*

</details>

## At a glance

The corpus per source:

| Source | Sentences | Words | Polygons | Languages | Regions | Relevant (LFM2.5) | Relevant (Gemma) | No answer (LFM2.5) | No answer (Gemma) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| wikipedia | 10 | 50 | 3 | 1 | 2 | 40.0% | 45.0% | 10.0% | 5.0% |
| **total** | 10 | 50 | 3 | 1 | 2 | 40.0% | 45.0% | 10.0% | 5.0% |

*Table: counts per source. Relevant is the share of sentences labelled `yes`. No answer is the share with no usable label.*

The 20 most common language labels:

![Sentences per language label (language + script), top 20](assets/languages.png)

*Figure: sentences per language label, the top 20 of the 1 labels. A label is a language and its script, for example `srp_Cyrl`.*

The size of the places with text: the median polygon covers 500 m². Half of them cover between 25 m² and 2.0 ha.

![Polygons per area, both axes in log scale](assets/areas.png)

*Figure: polygons with text per area, both axes in log scale. The dashed line is the median.*

<details>
<summary>Per continent</summary>

The sentences and polygons of each continent:

| Continent | Sentences | Linked polygons |
|---:|---:|---:|
| Europe | 10 | 3 |
| empty (at sea) | 1 | 1 |

*Table: sentences and their polygons per value of the `continent` column, from Natural Earth v5.1.2 as in PAMPA Photos.*

</details>

## How to use it

Read the first sentences, or load all the files of a language or a source, with `datasets`:

```python
from datasets import load_dataset

# The first sentences, without downloading the rest
first = load_dataset("me/data", split="train", streaming=True).take(10)

# One language
fra = load_dataset("me/data", data_files="data/*/fra_Latn/*.parquet", split="train")

# One source
wiki = load_dataset("me/data", data_files="data/wikipedia/*/*.parquet", split="train")
```

`load_dataset` downloads whole files, even for a few rows or columns. To read less, use [Polars](https://pola.rs). It
downloads only the columns you name, and skips the parts of the files that cannot hold your rows. The rows are sorted by
`region`, so a filter on `region` is much faster than one on `country`.

```python
import polars as pl

# The sentences of one region that describe land use, as LFM2.5 labelled them
relevant = (
    pl.scan_parquet("hf://datasets/me/data/data/*/*/*.parquet")
    .filter(pl.col("region") == "afghanistan", pl.col("label_lfm25") == "yes")
    .select("text", "language", polygon_id=pl.col("polygon_ids").list.first())
    .collect()
)

# The shapes of their polygons
shapes = (
    pl.scan_parquet("hf://datasets/me/data/polygons/shapes/*.parquet")
    .filter(pl.col("region") == "afghanistan")
    .select("polygon_id", "osm_tag", "geometry")
    .collect()
)
places = relevant.join(shapes, on="polygon_id")
```

To ask many questions, download the tables once and give Polars the local paths.

The whole corpus is 230 GB. Half of it is the full replies of the two labelling models, which few uses need. So download only the part you need, with [`hf download`](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
# The sentences, 9 GB
hf download me/data --repo-type dataset --local-dir pampa-corpus --include "data/*"

# Everything but the full replies, 115 GB
hf download me/data --repo-type dataset --local-dir pampa-corpus --exclude "labels/*/raw/*"
```

For another part, put its pattern after `--include`:

| Part | Pattern | Size |
|---|---|---|
| Sentences, with their places, labels and English translations | `data/*` | 9 GB |
| Sentences of one language, for example French | `data/*/fra_Latn/*` | 0.7 GB |
| Shapes of the polygons, with their EUNIS and WorldCover labels | `polygons/*` | 3 GB |
| Labels, with the reason of each failure | `labels/*/decisions.parquet` | 9 GB |
| Full replies of the labelling models | `labels/*/raw/*` | 115 GB |
| Vectors of the sentences that a model labelled relevant | `embeddings/*` | 54 GB |
| Vectors of the English translations | `embeddings_en/*` | 42 GB |
| Fetched pages and articles | `texts/*` | 13 GB |
| Benchmarks that chose the models | `benchmarks/*` | 2 GB |

*Table: the parts of the corpus and what each one downloads.*

Read the English text only, whatever the original language:

```python
english = (
    pl.scan_parquet("hf://datasets/me/data/data/wikivoyage/*/*.parquet")
    .select("id", "text_en", "translation")
    .collect()
)
```

## Data fields

Each row of `sentences` has these fields:

| Field | Type | Description |
|---|---|---|
| `id` | string | The id of the sentence |
| `text` | string | The sentence |
| `language` | string | Language and script, for example `fra_Latn` |
| `source` | string | `website`, `osm_description`, `wikipedia` or `wikivoyage` |
| `polygon_ids` | list[string] | The polygons that the text is linked to, for example `way/123` |
| `region` | string | The Geofabrik extract of the first polygon, for example `afghanistan` |
| `country`, `continent` | string | The country and continent of `lat` and `lon`, from the [Natural Earth](https://www.naturalearthdata.com) v5.1.2 borders. A place outside every border takes the nearest one within 0.1°, and is empty farther out at sea |
| `lat`, `lon` | float | The centre of the first polygon (WGS 84) |
| `name` | string | The OSM `name` of the first polygon |
| `osm_tag` | string | The main OSM tag of the first polygon, for example `landuse=forest` |
| `area_m2` | float | The area of the first polygon, in m² |
| `url` | string | The web page, the OSM object or the exact Wikipedia revision |
| `license` | string | `ODbL-1.0`, `CC-BY-SA-4.0` or `other` |
| `text_en` | string | The sentence in English, null when not translated |
| `translation` | string | `original` (already English), `nllb` (translated) or `unsupported` |
| `translation_language` | string | The NLLB code of the source language, for example `fra_Latn` |
| `translation_flags` | list[string] | The checks that the translation failed, for example `wrong_language` |
| `label_lfm25`, `label_gemma4` | string | Whether the sentence describes land use, says each model: `yes`, `no`, or `failed` when it gave no usable answer. The same as `decision` in `labels/` |
| `text_issue` | string | Why the text is probably not about the place, null when nothing was found. The web page now shows: `gambling`, `takeover` (likely another owner), `spam` (adult, drugs, pharmacy or loans), `domain_notice` (for sale, parked or expired) or `hosting_notice` (suspended or empty site). In Wikipedia and Wikivoyage, `edit_footer`: only the links that edit an infobox |

*Table: the fields of `sentences`.*

The `shapes` config has one row per polygon, with its `geometry` ([GeoParquet](https://geoparquet.org), WGS 84) and the fields of the place.

Each labelling model has its folder in `labels/` (`lfm25` is [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) and `gemma4` is [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it)). Its `decisions.parquet` has one row per sentence, and `data/` repeats its `decision`:

| Field | Type | Description |
|---|---|---|
| `id` | string | The `id` of the sentence |
| `text_sha256` | string | The SHA-256 of `text` |
| `decision` | string | `yes`, `no`, or `failed` when the model gave no usable answer |
| `failure` | string | Why the answer is not usable. Null when it is usable, or when the model never labelled the sentence |
| `answer` | string | `reasoned` (after thinking) or `direct`, null when `failed` |

*Table: the fields of `decisions.parquet`.*

`raw/` keeps the full output of the model, with its reasoning.

## Maps of the text

An embedding model turns each relevant sentence into a list of numbers. Sentences about similar things get similar numbers. These maps colour each area of the world by its kind of text. Areas with similar colours have similar text.

The relevant sentences in their original languages (1,234 distinct texts, 56 H3 cells):

![Colour map of the relevant sentences: red, green, blue = axes 1, 2, 3](assets/map_pca.png)

*Figure: red, green and blue are axes 1, 2 and 3. They explain 40.0%, 20.0% and 10.0% of the variance.*

<details>
<summary>Each axis on its own</summary>

The score of each cell on one axis:

![Axis 1 (red)](assets/map_pc1.png)
![Axis 2 (green)](assets/map_pc2.png)
![Axis 3 (blue)](assets/map_pc3.png)

*Figure: axes 1 to 3, from top to bottom. Green is negative and purple is positive.*

</details>

The relevant sentences in English, original and translated (1,111 distinct texts, 44 H3 cells):

![Colour map of the relevant sentences in English, original and translated: red, green, blue = axes 1, 2, 3](assets/map_pca_english_pool.png)

*Figure: red, green and blue are axes 1, 2 and 3. They explain 40.0%, 20.0% and 10.0% of the variance.*

<details>
<summary>Each axis on its own</summary>

The score of each cell on one axis:

![Axis 1 (red)](assets/map_pc1_english_pool.png)
![Axis 2 (green)](assets/map_pc2_english_pool.png)
![Axis 3 (blue)](assets/map_pc3_english_pool.png)

*Figure: axes 1 to 3, from top to bottom. Green is negative and purple is positive.*

</details>

<details>
<summary>How the maps are made</summary>

1. **Embed.** [`org/model`](https://huggingface.co/org/model) embeds the 1,234 distinct `text` of the sentences LFM2.5 labelled relevant. The English map uses the English ones among them, and the distinct English translations of the others. It leaves out the translations flagged `length_ratio_outlier` or `wrong_language`.
2. **Average.** Each H3 cell of about 250 km² takes the average of its sentences. A cell with fewer than 20 sentences stays grey.
3. **Find the main directions.** [PCA](https://en.wikipedia.org/wiki/Principal_component_analysis) finds the three directions in which the cells differ most. The variance of an axis is the share of the differences that it explains.
4. **Colour.** The scores on axes 1, 2 and 3 become red, green and blue.

</details>

## English translations

[`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B) translated 7 sentences (6 distinct texts from 2 source languages):

| `translation` | Sentences |
|---:|---:|
| `nllb` | 7 |
| `original` | 3 |

*Table: sentences per `translation` value.*

[`benchmarks/translation/`](https://huggingface.co/datasets/me/data/tree/main/benchmarks/translation) chose NLLB-200 3.3B from 17 open models. On the same 730,445 segments, it ranks 2nd on chrF++ (62.5), 4th on COMET-22 (0.877) and 5th on MetricX-24 (3.39), with 11% of the parameters of the largest model. Each sentence is translated alone, with greedy decoding.

`translation_flags` marks the translations that fail a check:

| Check | Sentences | Share of translated |
|---|---:|---:|
| truncated | 1 | 14.3% |

*Table: translated sentences per failed check.*

Four of the flags mark English that reads well but is wrong:

* `invented`: it has nothing to do with the source. NLLB does this mostly for names, links, coordinates and footnotes.
* `number_changed`: another number, for example 1883–1940 written 18831940.
* `unit_changed`: another unit with the same number, a wrong conversion, or dollars for euros.
* `direction_changed`: French "à l’est" (to the east) translated as west.

To leave them out:

```python
wrong = ["invented", "number_changed", "unit_changed", "direction_changed"]
right = pl.col("translation_flags").list.set_intersection(wrong).list.len() == 0
```

<details>
<summary>More details</summary>

* **Source language.** NLLB translates from the language in `translation_language`. Most of the time, it is the `language` of the row. But a web page gives one `language` to all its sentences, and some of them are in another language. So GlotLID v3 also reads each web sentence. If it finds another language with a probability of 0.9 or more, NLLB translates from that language. This is why NLLB translates from more languages than the `language` column has. 1 of the 2 source languages come only from 3 web sentences.
* **Chinese.** Text with more Traditional than Simplified characters is read as Traditional.
* **Not supported.** Latin, Western Frisian, Uzbek in Cyrillic, and romanized Indic and Arabic text.
* **Checks.** They are rules, so they make mistakes: about 9 in 10 of the sentences that `invented`, `number_changed` and `unit_changed` mark are really wrong (40 to 50 read by hand for each). They also miss errors. About 4% of the relevant sentences that pass them all still have a wrong fact (110 read).
* **Length.** The output can have 3 times the tokens of the source, up to 1,020. An output that reaches the limit gets the flag `truncated`.

</details>

## EUNIS labels

`polygons/eunis` gives each polygon its [EUNIS](https://zenodo.org/records/16985100) habitat classes and their shares. The shares count the pixels of the EUNIS map inside the polygon. 6 of the 7 polygons have a label. Join on `polygon_id`.

## WorldCover labels

`polygons/worldcover` gives each polygon its [ESA WorldCover 2021](https://esa-worldcover.org/en/data-access) land-cover classes and their shares, in the layout of the EUNIS labels. 5 of the 7 polygons have a label. Join on `polygon_id`.

## Files

```
data/<source>/<language>/train-*.parquet   the sentences
labels/<model>/decisions.parquet           one label per sentence
labels/<model>/raw/train-*.parquet         the full model outputs
polygons/shapes/train-*.parquet            the polygon shapes
embeddings/train-*.parquet                 relevant sentences, one vector each
polygons/eunis/train-*.parquet             the EUNIS habitat label of each polygon
polygons/worldcover/train-*.parquet        the WorldCover land-cover label of each polygon
embeddings_en/train-*.parquet              English translations, one vector each
texts/<source>/<table>/train-*.parquet     the fetched pages and articles
benchmarks/                                the benchmarks that chose the models
provenance/                                the upstream cards, manifests and code
explorer/                                  the files of the Corpus Explorer
stac/collection.json                       the area and dates, as a STAC Collection
CITATION.cff                               how to cite this version
```

The configs are `sentences` (default), `labels_lfm25`, `labels_gemma4`, `shapes`, `embeddings`, `eunis`, `worldcover`, `embeddings_en`. Each folder has a README. The [STAC Collection](stac/collection.json) lets Earth-observation tools find the corpus by area and date.

## How it was made

1. **Places.** [osmium](https://osmcode.org/libosmium/) takes the polygons from the 386 [Geofabrik](https://download.geofabrik.de) extracts of OpenStreetMap. The extracts are on the Hub at [`osm-geofabrik-raw-pbf-extracts`](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts/tree/9424ac4df21cc9c14566d1f0ab3a92d17699cf33).
2. **Text.** Each source fetched its text once. [Trafilatura](https://trafilatura.readthedocs.io) read the web pages. The Wikipedia and Wikivoyage articles are at a fixed revision. All this text is in [`texts/`](https://huggingface.co/datasets/me/data/tree/main/texts).
3. **Language.** [GlotLID v3](https://huggingface.co/cis-lmu/glotlid) reads each web page. [Lingua](https://github.com/pemistahl/lingua-py) reads each description. Wikipedia and Wikivoyage give the language of the article.
4. **Sentences.** [SaT](https://huggingface.co/segment-any-text/sat-3l-sm) splits the text into sentences. Very short sentences and edit links are removed.
5. **Labels.** Two LLMs label each sentence with the same prompt. [`benchmarks/relevance/`](https://huggingface.co/datasets/me/data/tree/main/benchmarks/relevance) chose them. It compares 52 model runs on 300 hand-labelled English sentences and their machine translations into 84 other languages.
6. **English translations.** NLLB-200 3.3B ([revision `1a07f7d`](https://huggingface.co/facebook/nllb-200-3.3B/tree/1a07f7d195896b2114afcb79b7b57ab512e7b43e)) translates the other sentences into English, with [CTranslate2](https://github.com/OpenNMT/CTranslate2).
7. **Embeddings of the relevant sentences.** [`org/model`](https://huggingface.co/org/model) embeds the distinct `text` of the sentences LFM2.5 labelled relevant, with the instruction `Instruct: x\nQuery: `. `embeddings` holds 987 vectors, one per distinct text. Join them on `text_sha256`, the SHA-256 of `text`. It also holds the sentences that only Gemma labelled relevant. The maps leave them out.
8. **Embeddings of the English translations.** The same model embeds the 4 distinct translations of the sentences that at least one model labelled relevant. `embeddings_en` holds them, keyed by `text_en_sha256`, the SHA-256 of `text_en`.

The two labelling models:

| | [`LiquidAI/LFM2.5-2.6B`](https://huggingface.co/LiquidAI/LFM2.5-2.6B) | [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it) |
|---|---|---|
| Folder | `labels/lfm25/` | `labels/gemma4/` |
| Benchmark macro F1 | 0.81 | 0.75 |
| Relevant | 31,777,817 (31.8%) | 36,187,145 (36.2%) |
| No usable answer | 3,619,673 (3.6%) | 181 |

*Table: the two labelling rounds. Shares are of the 99,887,086 sentences.*

The two models agree on 84.3% of the 96,267,323 sentences that both labelled. Where LFM2.5 has no answer, use the Gemma label.

<details>
<summary>More details</summary>

* **Language labels.** A label is an ISO 639-3 code and a script. The corpus has 1 languages. Some have more than one script, so there are 1 labels. A web sentence has the label of its page.
* **Polygons since v5.0.** [`pampa-corpus rebuild`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus) takes the polygons and their links to text from the extracts. 79 web pages (2,399 sentences) keep their v4.0.2 polygons. [`provenance/v5/rebuild.json`](https://huggingface.co/datasets/me/data/blob/main/provenance/v5/rebuild.json) counts them, and [#307](https://github.com/NoeFlandre/PAMPA/issues/307) tracks the fix.
* **Polygons with text.** 3 of the 7 polygons in `shapes` have text. The other polygons stay in `shapes`.
* **Repair (v4.0).** Gemma labelled its failed sentences again, with thinking. LFM2.5 did not, because the retries scored below the bar of the benchmark. [ADR 0004](https://github.com/NoeFlandre/PAMPA/blob/cda86c56165917f47fc71f14ff384cd332d87fe5/docs/adr/0004-repair-failed-labels.md) gives the rules. `labels/rounds.json` gives the settings of each round.
* **Code.** https://github.com/me/code

</details>

## Considerations for using the data

* **Personal information.** Web pages and descriptions can name people. Do not use the corpus to profile people.
* **Uneven coverage.** Some regions and languages have much more text than others.
* **Wrong languages.** Some `language` values are wrong, mostly in small languages. In v5.4, the language of 18% of the OSM description sentences is close to a guess (89% in Afrikaans), often because the text is very short, such as "rooftop". A web sentence has the language of its page, and about 2% of the non-English website sentences look English (26% in Welsh). Check the language again before you study a small language.
* **Linked, not grounded.** An OSM tag links a sentence to a polygon. Many sentences do not describe the land of the place.
* **Huge places.** In v5.4, 2.3% of the sentences (2.3 million) are tied to an area over 10,000 km², mostly a country or a region. Their location says little. The share is higher in some small Wikipedias: 52% in Sinhala, 21% in Icelandic. To leave them out, filter on `area_m2`.
* **Sites that changed hands.** Some web pages no longer showed their place when they were read. 11,462 pages (961,963 sentences, 2.5% of the web sentences) showed online gambling, other spam, a domain for sale or an empty server. Nothing is removed. To leave them out, keep the rows where `text_issue` is null. The list was made with word rules and reading. About one gambling page in ten also has real text of the place, and roughly 2,600 more pages of this kind are probably not found.
* **Edit links.** 54,057 sentences of Wikipedia and Wikivoyage are only the links that edit an infobox, such as "modifier - modifier le code". Their `text_issue` is `edit_footer`.
* **Labels are model outputs.** The two models disagree on about one sentence in six. The labels are noisy.
* **Very short texts.** In v5.4, 10% of the sentences that LFM2.5 calls relevant (3.3 million) have 25 characters or fewer in English. Many are wrong or only a name, such as "Frosty" or "Parking", but those from OSM descriptions are mostly right. To leave them out, keep the rows where `source` is `osm_description` or `text_en` is null (not translated) or longer than 25 characters.

## License

* OpenStreetMap data (polygons, tags and `osm_description` text): [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/), © OpenStreetMap contributors.
* Wikipedia and Wikivoyage text: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). `url` gives the exact revision.
* Web text (`license = other`): © the owners of each site, for research only. To remove content, open a discussion on this repository.
* `text_en`: a machine translation, with the license of `text`. The NLLB-200 weights are CC BY-NC 4.0.
* EUNIS labels (`polygons/eunis`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), from the [EUNIS habitat maps](https://zenodo.org/records/16985100) of Si-moussi et al. (2025).
* WorldCover labels (`polygons/worldcover`): [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), © ESA WorldCover project 2021. Contains modified Copernicus Sentinel data (2021) processed by the ESA WorldCover consortium.
* Wikidata facts in `texts/wikidata/`: [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The rest of `texts/` has the terms above.
* `benchmarks/`: the terms above, and the licenses of FLORES+, Tatoeba, NTREX and WMT for their text.

## Changelog

<details>
<summary>Each Hub tag and its code release</summary>

The changes per version, newest first:

| Hub tag | Date | Change | Code release |
|---|---|---|---|
| v5.5 | 2027-01-04 | A sentence has a vector when at least one model labelled it relevant ([#745](https://github.com/NoeFlandre/PAMPA/issues/745)). The 9,005,312 sentences that only Gemma labelled relevant had none. `embeddings/` has 6,821,761 more vectors and `embeddings_en/` 4,979,137 more. The vectors of v5.4 stay as they were. The new column `text_issue` says why a text is probably not about its place ([#757](https://github.com/NoeFlandre/PAMPA/issues/757), [#361](https://github.com/NoeFlandre/PAMPA/issues/361)). `translation_flags` has four new values, for translations that invent or change facts ([#762](https://github.com/NoeFlandre/PAMPA/issues/762)). `text_en` stays as it was. Nothing else changes in the data. | [#745](https://github.com/NoeFlandre/PAMPA/issues/745) |
| v5.4 | 2026-12-27 | Each sentence has its two land-use labels beside it, in the new columns `label_lfm25` and `label_gemma4`, so filtering on them needs no join ([#643](https://github.com/NoeFlandre/PAMPA/issues/643)). `labels/` stays as it was. 60 polygons have the centre and area of their geometry, 2 have their full `osm_tag`, and their 2,411 sentences follow ([#607](https://github.com/NoeFlandre/PAMPA/issues/607)). Nothing else changes in the data. | [PR 608](https://github.com/NoeFlandre/PAMPA/pull/608) |
| v5.3 | 2026-12-23 | The country and continent of a place come from its coordinates and the Natural Earth v5.1.2 borders, as in PAMPA Photos ([#549](https://github.com/NoeFlandre/PAMPA/issues/549)). `sentences` and `shapes` have a new `country` column. `continent` takes the names of Natural Earth, for example `North America`. There, a country has one continent: Russia and the French overseas regions are in Europe, Turkey is in Asia, and Central America is in North America. Nothing else changes. | [PR 550](https://github.com/NoeFlandre/PAMPA/pull/550) |
| v5.2 | 2026-12-19 | `benchmarks/relevance/` keeps the 52 runs that completed it ([#491](https://github.com/NoeFlandre/PAMPA/issues/491)). `benchmarks/translation/` is rerun and rescored, every model on the same 730,445 segments ([#496](https://github.com/NoeFlandre/PAMPA/issues/496)). Card charts on white. The data is the same as in v5.1. | [`v3.0.0`](https://github.com/NoeFlandre/PAMPA/releases/tag/v3.0.0) |
| v5.1 | 2026-12-15 | `texts/` has one folder per source and one row per key. The sentence tables, the first LFM2.5 labels and build-only columns left it (all still at v5.0). `provenance/` keeps only the v5.0 rebuild report. The old source cards and the code bundles stay at v4.0.2 ([#399](https://github.com/NoeFlandre/PAMPA/issues/399)). | corpus-v5.1 |
| v5.0.1 | 2026-12-15 | The 26 polygons that cross the antimeridian get their real centroid and area ([#432](https://github.com/NoeFlandre/PAMPA/issues/432)). Kiribati moves from the Indian Ocean back to the Pacific. The 86,657 sentences of these polygons take their new place. Nothing else changes. | [`3835785`](https://github.com/NoeFlandre/PAMPA/commit/383578576411b87bb10bb38f622603b35c0cf031) |
| v5.0 | 2026-12-13 | The corpus is built from the Geofabrik extracts ([#276](https://github.com/NoeFlandre/PAMPA/issues/276)). Every sentence keeps its text and labels. Polygon ids are OpenStreetMap ids. `texts/` and `provenance/sources/` replace `sources/`, which stays at v4.0.2. Maps at H3 resolution 5. A shorter card. | corpus-v5.0 |
| v4.0.2 | 2026-12-11 | `sources/extracts.csv`: one record per source and extract ([#266](https://github.com/NoeFlandre/PAMPA/issues/266)) | v2.0.0 |
| v4.0.1 | 2026-12-11 | `wrong_language` checked again with GlotLID v3 ([#248](https://github.com/NoeFlandre/PAMPA/issues/248)) | v2.0.0 |
| v4.0 | 2026-12-11 | A decision from both models for every sentence. An `answer` column. One `raw/` layout. New and edited sentences translated and embedded. | v2.0.0 |
| v3.5 | 2026-12-09 | Code links point to the git bundles in `provenance/code/` | v2.0.0 |
| v3.4 | 2026-12-09 | `benchmarks/` and `sources/` added | v2.0.0 |
| v3.3 | 2026-12-09 | WorldCover labels of every polygon | v2.0.0 |
| v3.2 | 2026-12-09 | Every table and figure has a caption | v2.0.0 |
| v3.1 | 2026-12-09 | No-answer shares of both models. Languages counted by ISO code. | v2.0.0 |
| v3.0 | 2026-12-09 | One config per kind of table. Pin `revision="v2.7"` for the old names. | v2.0.0 |
| v2.7 | 2026-12-09 | A STAC Collection, `stac/collection.json` | v2.0.0 |
| v2.6 | 2026-12-05 | The shapes config named `shapes` | v2.0.0 |
| v2.5 | 2026-12-03 | Principal components maps rebuilt on the text-keyed vectors | v1.0.0 |
| v2.4 | 2026-12-03 | Vectors for the relevant sentences that had none | v1.0.0 |
| v2.3 | 2026-12-02 | Vectors at top level, keyed by text | v1.0.0 |
| v2.2 | 2026-12-01 | Gemma labels for every row | v1.0.0 |
| v2.1 | 2026-11-28 | LFM2.5 round: one decisions file, raw outputs in four shards | v1.0.0 |
| v2.0 | 2026-11-28 | Labels moved to a `labels/` folder | v1.0.0 |
| v1.6 | 2026-11-26 | Principal components section reworded | v1.0.0 |
| v1.5 | 2026-11-23 | Principal components section in plain terms | v1.0.0 |
| v1.4 | 2026-11-16 | Principal components maps of the relevant sentences | v1.0.0 |
| v1.3 | 2026-11-16 | `embeddings_en`: vectors of the English translations | v1.0.0 |
| v1.2 | 2026-11-16 | Sentence embeddings and EUNIS labels of the polygons | v1.0.0 |
| v1.1 | 2026-11-16 | English translations (NLLB-200 3.3B) | v1.0.0 |
| v1.0 | 2026-10-24 | First release | none |

*Table: one row per Hub tag.*

</details>

## Citation

Paper: [PAMPA: Photos And Multilingual Polygon Annotations](https://arxiv.org/abs/2612.48898)

```bibtex
@misc{flandre2026pampacorpus,
  author       = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  title        = {PAMPA Corpus},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus}}
}
```
