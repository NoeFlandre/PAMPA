# PAMPA Corpus

Code that builds and publishes [`NoeFlandre/PAMPA-Corpus`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus):
multilingual sentences tied to OpenStreetMap polygons, each labelled for land-use / land-cover relevance.

Since v5.0 it is built straight from the [Geofabrik extracts](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts)
(the OpenStreetMap polygons) and the corpus's own `texts/` folder (the text fetched for them), with
`pampa-corpus rebuild`:

| Text | Tied to polygons by |
|---|---|
| websites | the polygon's `website` tag |
| OSM descriptions | the polygon's `description*` tags |
| Wikipedia and Wikivoyage articles | the polygon's `wikidata` / `wikipedia` tags |

Start with the [status](status.md) page for what is done and what is next. The [pipeline](pipeline.md) page describes each stage,
and the [commands](commands.md) page lists every command and its options.
