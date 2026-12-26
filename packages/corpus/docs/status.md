# Status

What is done and what is next. Last update: 2026-12-26. Open items are the [open issues](https://github.com/NoeFlandre/PAMPA/issues).

## Done

Published on the Hub as [`NoeFlandre/PAMPA-Corpus`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus), tag **v5.3**:

- **v2.2:** relevance labels from two rounds, LFM2.5 (31.9M sentences labelled yes) and Gemma (34.7M yes; 4.65M rows failed and stay out of the yes pool).
- **v2.3:** vectors in top-level folders keyed by text: `embeddings/` by `text_sha256`, `embeddings_en/` by `text_en_sha256`.
- **v2.4:** vectors for the about 18M relevant texts that had none.
- **v2.5:** principal-component maps rebuilt on the text-keyed vectors, at H3 resolution 4.
- **v2.6:** layout pass: `embeddings`, `embeddings_en`, `unlabelled` and each round's `raw/` resharded to `train-NNNNN-of-MMMMM` files of 300 MB (vectors, `unlabelled`) or 1 GB (`raw/`); config `polygons` renamed `shapes`.
- **v3.0:** one config per kind of table (`sentences`, `unlabelled`, `labels_<model>`, `shapes`, `eunis`, `embeddings`, `embeddings_en`); the 99 source and language configs removed, since `language` and `source` are columns and folders.
- **v3.1 to v3.3:** card captions and intros; WorldCover labels of every polygon (`polygons/worldcover`).
- **v3.4, v3.5:** the relevance benchmark, its gold set, the translation benchmark and the three source datasets
  folded in (`benchmarks/`, `sources/`); the code of the retired repositories kept as git bundles in
  `provenance/code/`.
- **v4.0:** every sentence has a decision from both rounds: Gemma's failed sentences labelled again, LFM2.5's kept
  as `failed` ([ADR 0004](adr/0004-repair-failed-labels.md)); the texts v3.0 left unsplit labelled and moved into
  `data/` ([ADR 0005](adr/0005-unsplit-texts.md)); new and edited sentences translated and embedded.
- **v5.0:** built straight from the 386 Geofabrik extracts and the fetched text (`texts/`), with
  `pampa-corpus rebuild`; `sources/` removed ([#276](https://github.com/NoeFlandre/PAMPA/issues/276)).
- **v5.0.1 to v5.2:** the 26 polygons that cross the antimeridian get their real centroid and area
  ([#432](https://github.com/NoeFlandre/PAMPA/issues/432)); `texts/` has one folder per source; `provenance/` keeps
  only the v5.0 rebuild report; the shapes are MultiPolygons in row groups the Hub viewer reads; the translation
  benchmark is rerun and rescored ([#496](https://github.com/NoeFlandre/PAMPA/issues/496)).
- **v5.3:** the country and continent of a place come from its coordinates and the Natural Earth borders, as in
  PAMPA Photos, and `sentences` and `shapes` have a `country` column
  ([#549](https://github.com/NoeFlandre/PAMPA/issues/549)).
- **Card:** both labelling rounds side by side, the explorer Space linked, the pipeline drawing, languages counted by ISO code.
- **Explorer:** the [PAMPA Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer) Space and its data repository.

## Next

Version 0 of the preprint uses **v5.3**. New work waits until after the preprint. Issues labelled `post-v0` list it,
each with its plan.

Not planned: retrying Gemma's 4,652,060 failed rows. Nearly all are unclosed thinking that stopped on its own, so a larger token budget would not recover them ([#8](https://github.com/NoeFlandre/PAMPA/issues/8)).
