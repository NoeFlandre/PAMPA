<div align="center">

# 🌍 PAMPA

**Photos And Multilingual Polygon Annotations: geolocated text and photos that describe the Earth's surface, tied to the places they describe**

[![CI](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NoeFlandre/PAMPA/actions/workflows/ci.yml?query=branch%3Amain)
[![Python 3.13+](https://img.shields.io/badge/Python-3.13%2B-3776AB?logo=python&logoColor=white)](https://www.python.org)
[![uv](https://img.shields.io/badge/built%20with-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[![Paper](https://img.shields.io/badge/arXiv-2612.48898-B31B1B)](https://arxiv.org/abs/2612.48898)
[![Project page](https://img.shields.io/badge/Project%20page-docs-8A2BE2)](https://noeflandre.github.io/PAMPA/)
[![Corpus](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Corpus-FFD21E)](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus)
[![Photos](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Photos-FFD21E)](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos)
[![Assessment](https://img.shields.io/badge/%F0%9F%A4%97%20Dataset-Assessment-FFD21E)](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment)
[![Corpus Explorer](https://img.shields.io/badge/%F0%9F%A4%97%20Explorer-Corpus-FF9D00)](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer)
[![Photos Explorer](https://img.shields.io/badge/%F0%9F%A4%97%20Explorer-Photos-FF9D00)](https://huggingface.co/spaces/NoeFlandre/PAMPA-Photos-Explorer)

[Noé Y. Flandre](https://scholar.google.com/citations?user=NOvshPMAAAAJ)<sup>1</sup> ·
[Ananthu Aniraj](https://scholar.google.com/citations?user=fQvQIsUAAAAJ)<sup>1</sup> ·
[Roberto Interdonato](https://scholar.google.com/citations?user=GWACYGoAAAAJ)<sup>2</sup> ·
[Hugo Riffaud de Turckheim](https://scholar.google.com/citations?user=LySAkWIAAAAJ)<sup>1</sup> ·
[Sara Beery](https://scholar.google.com/citations?user=Hbr4c10AAAAJ)<sup>3</sup> ·
[Sylvain Lobry](https://scholar.google.com/citations?user=lNk1tooAAAAJ)<sup>4</sup> ·
[Diego Marcos](https://scholar.google.com/citations?user=IUqydU0AAAAJ)<sup>1</sup>

<sub><sup>1</sup>EVERGREEN, Inria, Univ. Montpellier, France · <sup>2</sup>CIRAD, UMR TETIS, Montpellier, France ·
<sup>3</sup>MIT CSAIL, Cambridge, MA, USA · <sup>4</sup>Université Paris Cité, LIPADE, Paris, France</sub>

</div>

## 📌 Description

PAMPA collects, filters and evaluates geolocated text that describes the Earth's surface. It holds 118M texts: 99.9M sentences
in 88 languages from websites, OpenStreetMap descriptions and Wikipedia / Wikivoyage articles, each tied to its OpenStreetMap polygon, and 17.8M captions generated from 8.9M geotagged photos from eight public platforms, two per photo. Every place keeps its location (coordinates or polygon footprint), so text, imagery or land-cover maps can be matched.

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/assets/corpus-map-grid.webp" alt="World map of the corpus sentences per H3 cell: densest in Europe, North America and Japan, present on every continent."><br>🗺️ <b>Corpus</b>: sentences per H3 cell</td>
    <td width="50%" align="center"><img src="docs/assets/photos-map-captioned-grid.webp" alt="World map of the captioned photos per H3 cell, all platforms pooled: densest in Europe and North America, along roads on every continent."><br>📷 <b>Photos</b>: captioned photos per H3 cell</td>
  </tr>
</table>

## 🧩 Packages

This repository holds all of the code as Python packages. All data is open source on the Hugging Face Hub:

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/assets/corpus-pipeline.svg" alt="How the corpus is made: OpenStreetMap polygons link to websites, description tags and Wikipedia articles; their sentences are labelled for land use, translated and embedded."><br><b>Corpus</b>: polygons ➜ sentences ➜ labels, translation, embeddings</td>
    <td width="50%" align="center"><img src="docs/assets/photos-pipeline.svg" alt="How the photos are made: photo links from eight platforms are stored, capped per H3 cell, scored, captioned twice and embedded."><br><b>Photos</b>: photo links ➜ stored photos ➜ scores, captions, embeddings</td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/assets/assessment-pipeline.svg" width="60%" alt="The evaluation: sentences and captions go to nearest neighbours and a language model, whose classes are checked against EUNIS and WorldCover maps."><br><b>Assessment</b>: how much a sentence or a caption tells about its place, checked against EUNIS and WorldCover</td>
  </tr>
</table>

| Package | Dataset | What it does |
|---|---|---|
| [`packages/corpus`](packages/corpus) | [`NoeFlandre/PAMPA-Corpus`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) | Builds the corpus. It includes multilingual sentences tied to OpenStreetMap polygons, labelled for land-use relevance by two LLMs, translated to English and embedded. |
| [`packages/photos`](packages/photos) | [`NoeFlandre/PAMPA-Photos`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) | Recovers geotagged photos from public platforms and describes each one. Every photo has two captions, their embeddings and a landscape score. |
| [`packages/assessment`](packages/assessment) | [`NoeFlandre/PAMPA-Assessment`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) | Evaluates both. We check how well an LLM or a nearest-neighbour vote recovers the EUNIS habitat or WorldCover land cover of a place from its sentences or its photo captions. |
| [`packages/common`](packages/common) | | The code and tooling the three others share, namely Hub retries, Grid'5000 helpers, card checks, quality gates and the shared job files. |

The corpus and the photos are built independently. The assessment reads both, each pinned to a fixed revision.
All heavy computation runs on [Grid'5000](https://www.grid5000.fr). Each package's `docs/status.md` says what is
done and what is next. Open items are the [open issues](https://github.com/NoeFlandre/PAMPA/issues).

## 🚀 Use the data

You need none of this code to use the data. Each dataset loads from the Hub with
[`datasets`](https://huggingface.co/docs/datasets) or reads as Parquet with [Polars](https://pola.rs).

```python
from datasets import load_dataset

# Sentences tied to OpenStreetMap polygons (one config per table; streaming reads the first rows in seconds)
sentences = load_dataset("NoeFlandre/PAMPA-Corpus", "sentences", split="train", streaming=True)
# Geotagged photos with their place and licence; the image is stored when its licence is open (else None)
photos = load_dataset("NoeFlandre/PAMPA-Photos", "photos", split="train", streaming=True)
# The evaluation's scores, one row per task, pool, model and method (600 rows)
results = load_dataset("NoeFlandre/PAMPA-Assessment", "results", split="train")
```

```python
import polars as pl

# French Wikipedia sentences and where they are, read straight from the Hub
french = pl.scan_parquet("hf://datasets/NoeFlandre/PAMPA-Corpus/data/wikipedia/fra_Latn/*.parquet")
french.select("text", "lat", "lon").head().collect()
```

| Dataset | Configs | What a row is |
|---|---|---|
| [Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) | `sentences`, `labels_lfm25`, `labels_gemma4`, `shapes`, `embeddings`, `embeddings_en`, `eunis`, `worldcover` | a sentence and the polygons it describes, a model's relevance label, a polygon's shape, a vector |
| [Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) | `photos` (or one per platform), `index`, `captions_*`, `caption_embeddings_*`, `embeddings`, `scores`, `flags`, `polygons` | a photo, its place and licence (and the image, when the licence is open), its captions, vectors and landscape score, the Corpus polygons it was taken in |
| [Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) | `results`, `llm_predictions`, `knn_predictions` | a score, one prediction of the language model or of the nearest neighbours |

Each card explains every column. To pin a version, pass a Hub tag as `revision=` (for example
`revision="v5.4"` for the Corpus), the cards list them.

## 🗂️ Layout

```
packages/<name>/       a package: pyproject.toml, uv.lock, src, tests, docs, scripts, Makefile
.github/workflows/     one set of workflows; CI checks the packages a change touches
Makefile               make check runs every package's checks and the workflow checks
docs/                  the landing page of the documentation site and its assets
```

Each package keeps its own `uv.lock`: their dependencies can't share one environment (SGLang, which the corpus
labelling uses, needs an older `huggingface-hub` than the assessment). The three dataset packages depend on
`packages/common` by path, so a change to common lands with the changes it needs, in one pull request.

## 🛠️ Development

Requires [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/NoeFlandre/PAMPA.git
cd PAMPA/packages/corpus   # or assessment, photos, common
uv sync
make check
```

Every package is held to the same bar: ruff, ty, deptry, tests first, 100% line and branch coverage, a CRAP
score below 6, nightly mutation testing, strict docs builds and, for the datasets, frozen card skeletons. How to
report a problem and send a pull request: [CONTRIBUTING.md](CONTRIBUTING.md).

## 📜 History

PAMPA was called GeoReSeT until December 2026, so older commits, tags and issues use that name. The four packages were separate repositories until December 2026: `GeoReSeT-Corpus` (this repository, renamed),
`GeoReSeT-Corpus-Assessment`, `GeoReSeT-geotagged-photos` and `GeoReSeT-common`. Their full histories were
merged here with every commit kept, so a commit that a dataset card or a `code_commit` column names resolves at
`https://github.com/NoeFlandre/PAMPA/commit/<sha>`. The ten earlier repositories behind the datasets (source
fetchers, the polygon extraction, benchmarks, the gold set, the first labelling pipeline, translation, the
iNaturalist filter) were merged the same way: [PROVENANCE.md](PROVENANCE.md) says what each one produced and where
to read it as it ran.

## 📝 Citation

To cite PAMPA as a whole, cite the paper: [PAMPA: Photos And Multilingual Polygon Annotations](https://arxiv.org/abs/2612.48898). To cite the code, use [`CITATION.cff`](CITATION.cff), or "Cite this repository" on GitHub. To cite one dataset,
use the citation on its card. Each package also has its own `CITATION.cff`.

## ⚖️ License

MIT, see [LICENSE](LICENSE). The datasets have their own licences, given on their cards.
