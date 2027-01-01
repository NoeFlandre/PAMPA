---
title: PAMPA Corpus Explorer
emoji: 🌍
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
pinned: true
license: mit
short_description: Map and search sentences that describe the land, worldwide
datasets:
  - NoeFlandre/PAMPA-Corpus
  - NoeFlandre/PAMPA-Assessment
models:
  - microsoft/harrier-oss-v1-0.6b
tags:
  - geospatial
  - openstreetmap
  - land-use
  - semantic-search
  - h3
  - multilingual
---

# PAMPA Corpus Explorer

A world map of sentences that describe the land: its use, its cover and its environment. They come from
websites, OpenStreetMap descriptions, Wikipedia and Wikivoyage, in 88 languages. Each sentence is tied to an
OpenStreetMap place.

## What you can do

- **Look.** Each glowing hexagon is a place. The brighter it is, the more sentences about the land come from there.
- **Read.** Click a hexagon to read its sentences, each with an English translation and a link to its source.
- **Search.** Describe a landscape in any language. The closest sentences show on the map and in a list.
- **Filter.** Keep only some sources or languages. The map and the list update at once.
- **Colour by similarity.** The *PCA* layer gives similar colours to places with similar sentences.
- **Wander.** Press *Surprise me* to land somewhere at random.

## Ask from an AI assistant

Claude, and any other assistant that accepts MCP servers, can search this explorer and answer with real sentences and
their links. The address to give it is:

```text
https://noeflandre-pampa-corpus-explorer.hf.space/gradio_api/mcp/
```

- **Claude:** open *Customize > Connectors*, press *Add custom connector* and paste the address. It needs no sign-in. The
  free plan accepts one custom connector.
- **Claude Code:** `claude mcp add --transport http pampa-corpus-explorer https://noeflandre-pampa-corpus-explorer.hf.space/gradio_api/mcp/`

Then ask, for example, "What do people write about the land around Montpellier?" The assistant has two tools:

| Tool | What it does |
|---|---|
| `search_sentences` | finds the sentences closest in meaning to a description |
| `sentences_around` | gives the sentences closest to a latitude and longitude, up to 500 km away |

Each result comes with its place, source, licence and link. The tools only read, give at most 20 results, and cover
the sample of this explorer, not the whole dataset. A search uses a free GPU. When there is none,
it runs on the CPU, a few seconds slower.

## About the data

- The sentences come from the [PAMPA Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus).
  Only the sentences that [LFM2.5](https://huggingface.co/LiquidAI/LFM2.5-2.6B) labelled as describing the land
  are shown.
- The map counts all of them. Reading and search use a sample of about 1.5 million, spread over places and
  sources.
- English translations are by NLLB-200. Search uses [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b)
  embeddings of the original sentences and their translations.
- How good the labels are is measured in
  [PAMPA Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment).

## Good to know

- Machines labelled and translated the sentences. Some labels and translations are wrong. To report one,
  press *This is wrong* on its card. It opens a discussion on the dataset, already filled in.
- Website text belongs to its owners and is shown for research.

## Licenses

OpenStreetMap text: ODbL 1.0, © OpenStreetMap contributors. Wikipedia and Wikivoyage text: CC BY-SA 4.0 (each
sentence links its article revision). Basemap © CARTO, © OpenStreetMap contributors. The app is MIT.

## Code

The code and how the data is built are in
[`packages/corpus/space`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/corpus/space) of the PAMPA
repository. To run the app on your machine:

```bash
uv sync --group gpu
EXPLORER_DATA=/path/to/explorer uv run python app.py
```

`EXPLORER_DATA` is a copy of the [`explorer/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/main/explorer)
folder of the corpus dataset. Without a GPU, search runs on the CPU.

## Citation

Paper: [PAMPA: Photos And Multilingual Polygon Annotations](https://arxiv.org/abs/2612.48898)

```bibtex
@misc{flandre2026pampa,
  title  = {PAMPA Corpus},
  author = {Flandre, No{\'e} Y. and Aniraj, Ananthu and Interdonato, Roberto and Riffaud de Turckheim, Hugo and Beery, Sara and Lobry, Sylvain and Marcos, Diego},
  year   = {2026},
  url    = {https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus}
}
```
