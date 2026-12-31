---
title: PAMPA Photos Explorer
emoji: 🌍
colorFrom: yellow
colorTo: pink
sdk: gradio
sdk_version: 6.33.0
python_version: "3.12"
app_file: app.py
license: mit
short_description: Browse and search 6.8M geotagged photos on a world map
datasets:
  - NoeFlandre/PAMPA-Photos
  - NoeFlandre/PAMPA-Assessment
models:
  - microsoft/harrier-oss-v1-0.6b
tags:
  - geospatial
  - image-captioning
  - semantic-search
  - maps
---

# PAMPA Photos Explorer

A world map of about 6.8 million open, geotagged outdoor photos. Two AI models describe each photo in a
paragraph. Search these descriptions in plain words, and see where the matching photos are.

## What you can do

- **Explore.** Click the map to see the photos taken near a point. Press *Surprise me* to land somewhere at random.
- **Search.** Describe a landscape, for example "rice terraces" or "alpine lake below snowy peaks". The closest
  photos show on the map and in a list.
- **Compare.** Read the two descriptions of a photo side by side, and see how much they agree.
- **Colour by similarity.** The *PCA* layer gives similar colours to places with similar photos.
- **Filter.** Keep only some sources (Flickr, Mapillary, iNaturalist, Wikimedia Commons, camera traps).

## Ask from an AI assistant

Claude, and any other assistant that accepts MCP servers, can search this explorer and answer with real photos and
their links. The address to give it is:

```text
https://noeflandre-pampa-photos-explorer.hf.space/gradio_api/mcp/
```

- **Claude:** open *Customize > Connectors*, press *Add custom connector* and paste the address. It needs no sign-in. The
  free plan accepts one custom connector.
- **Claude Code:** `claude mcp add --transport http pampa-photos-explorer https://noeflandre-pampa-photos-explorer.hf.space/gradio_api/mcp/`

Then ask, for example, "What does the land look like around Montpellier?" The assistant has two tools:

| Tool | What it does |
|---|---|
| `search_photos` | finds the photos closest in meaning to a description |
| `photos_around` | gives the photos closest to a latitude and longitude, up to 500 km away |

Each result comes with its captions, licence, credit and the link of its page. The tools only read, give at most 20 results, and cover
the sample of this explorer, not the whole dataset. A search uses a free GPU. When there is none,
it runs on the CPU, a few seconds slower.

## About the data

- The photos come from the [PAMPA Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos)
  dataset. Only openly licensed photos are shown.
- The descriptions are by Gemma 4 E4B and LFM3-VL 2B. Search uses
  [Harrier](https://huggingface.co/microsoft/harrier-oss-v1-0.6b) embeddings of these descriptions.
- The map counts every photo. The lists show a sample of about 462,000 photos: one per source in each map cell.

## Good to know

- Machines wrote the descriptions, and nobody checked them. They can be wrong. To report one, press
  *This is wrong* on the photo. It opens a discussion on the dataset, already filled in.
- Some photo locations are wrong, as in the sources.
- Each photo shows its license and a link to its page at the source.
- To have a photo removed, open a discussion on this Space.

## Credits

Photos: [Flickr](https://www.flickr.com), [Mapillary](https://www.mapillary.com) (CC BY-SA 4.0),
[iNaturalist](https://www.inaturalist.org), [Wikimedia Commons](https://commons.wikimedia.org) (authors from
[Google Landmarks v2](https://github.com/cvdfoundation/google-landmark)), [Snapshot USA](https://www.snapshot-usa.org),
[iWildCam](https://github.com/visipedia/iwildcam_comp), [Wildlife Insights](https://www.wildlifeinsights.org) and
[WildObs](https://wildobs.org.au). Basemap © [OpenStreetMap](https://www.openstreetmap.org/copyright) contributors ©
[CARTO](https://carto.com/attributions). The app is MIT.

## Code

The code and how the sample is built are in
[`packages/photos`](https://github.com/NoeFlandre/PAMPA/tree/main/packages/photos) of the PAMPA repository.
To run the app on your machine:

```bash
uv sync --group gpu
EXPLORER_DATA=/path/to/explorer uv run python app.py
```

`EXPLORER_DATA` is a copy of the [`explorer/`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos/tree/main/explorer)
folder of the dataset (about 14 GB). Without a GPU, search runs on the CPU.

Paper: [PAMPA: Photos And Multilingual Polygon Annotations](https://arxiv.org/abs/2612.48898)

To cite, see [`CITATION.cff`](https://github.com/NoeFlandre/PAMPA/blob/main/packages/photos/CITATION.cff).
