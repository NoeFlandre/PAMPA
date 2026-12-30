# Provenance of the earlier code

Before the four packages, ten repositories produced parts of the PAMPA datasets: the source fetchers, the
polygon extraction, the benchmarks, the gold set, the first labelling pipeline, translation, the GPU dispatcher and
the iNaturalist filter. Their full histories were merged into this repository, so every commit SHA that a dataset
card, a manifest or a `code_commit` column names resolves at `https://github.com/NoeFlandre/PAMPA/commit/<sha>`.
Their code is no longer on `main`: it ran once, and a stage that must run again is rewritten as tested package code
(for example `pampa-corpus extract` in [`packages/corpus`](packages/corpus) reproduces the polygon selection of the
three `osm-polygon-*` repositories, and `pampa_common.dispatch` is the dispatcher).

To read one of them as it ran, check out its last commit below (`git checkout <sha>`, or browse
`https://github.com/NoeFlandre/PAMPA/tree/<sha>`). Each history, with its branches and tags, is also kept as a
git bundle in the Corpus dataset at tag v4.0.2, under
[`provenance/code/<repository>.bundle`](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/v4.0.2/provenance/code)
(`git clone <repository>.bundle`).

| Repository | Last commit | What it produced | Used by |
|---|---|---|---|
| `osm-polygon-description-tag` | [`5068acd`](https://github.com/NoeFlandre/PAMPA/tree/5068acd63a9111e0ddde6bd594c854c805efa846) | the polygons with a `description` tag, and their texts | Corpus `sources/description/`, up to v4.0.2 |
| `osm-polygon-website-tag` | [`e1fab8b`](https://github.com/NoeFlandre/PAMPA/tree/e1fab8baec9d4c34db5acee199f104cc5f9fc0bb) | the polygons with a website, and their web pages (Trafilatura) | Corpus `sources/website/`, up to v4.0.2 |
| `osm-polygon-wikidata-only` | [`d735ccb`](https://github.com/NoeFlandre/PAMPA/tree/d735ccb7cb4cd0466230397db8614e5d494595cf) | the polygons with a Wikidata or Wikipedia tag, and their Wikipedia and Wikivoyage articles (V2) | Corpus `sources/wiki/`, up to v4.0.2 |
| `filter-osm-datasets-llms-landuse` | [`637bec8`](https://github.com/NoeFlandre/PAMPA/tree/637bec8b52846c66cd238b9cc9bdb269d84afe3e) | the first land-use labels of the three sources | Corpus `sources/*/labels/`, up to v4.0.2 |
| `benchmark-llms-landuse-relevance` | [`d14f93c`](https://github.com/NoeFlandre/PAMPA/tree/d14f93cbd492edd12332d9b1eb1bccbb6fe54c5e) | the relevance benchmark that chose the labelling model, prompt and parser | Corpus `benchmarks/relevance/` |
| `landuse-sentence-relevance-golden-human-set` | [`23b8919`](https://github.com/NoeFlandre/PAMPA/tree/23b891975ea1d5c6b2962630722966088c8d9f41) | the 300 human-labelled sentences of the benchmark | Corpus `benchmarks/relevance/items.parquet` |
| `llms-xx-to-en-translation` | [`e7f67be`](https://github.com/NoeFlandre/PAMPA/tree/e7f67be4ac46912f9ae532b7f6ab25e5d75b990e) | the translation benchmark and its checks | ported to `pampa_corpus.translation_benchmark` (Corpus `benchmarks/translation/`) and `pampa_corpus/translate/checks.py` |
| `g5k-dispatch` | [`a5fc5d2`](https://github.com/NoeFlandre/PAMPA/tree/a5fc5d2049cd618ffb70d3686ffb889852e0926e) | the Grid'5000 GPU dispatcher of the translation and English-embedding jobs | ported to `pampa_common.dispatch` |
| `GeoReSeT-Corpus-Eval` | [`0f8d706`](https://github.com/NoeFlandre/PAMPA/tree/0f8d706e6ab497279ae123151e05912f70f1180a) | the first polygon labelling of the Assessment | Assessment `labelling.py` (ported from `0f8d706`) |
| `inat-landscape-filtering` | [`da95d8d`](https://github.com/NoeFlandre/PAMPA/tree/da95d8dc42b326cb64f0f0d29820439113c22d01) | the iNaturalist landscape selection ([dataset](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering)) | Photos `landscape.py` |

Until they were removed, all ten sat side by side under `upstream/`:
[`upstream/` at its last commit](https://github.com/NoeFlandre/PAMPA/tree/9a0f244d19950dd91b845ece9c567d640f125c4c/upstream).

# Provenance of the outside inputs

[`inputs.csv`](inputs.csv) lists the models, test sets, maps and files that the code reads from other people, and the
commits of our own datasets that it reads. Each has the version or checksum that the code locks, its size, its licence
and where we hold a copy. A file that no longer matches is refused. The outputs made from them are in our datasets, so
losing an input stops a rerun but loses no published data.

The rest is locked elsewhere:

- **Python and Node libraries**: each `uv.lock`, `package-lock.json` and `translation_metrics.py.lock` holds their
  versions and hashes.
- **OpenStreetMap**: the 386 Geofabrik extracts are kept in
  [osm-geofabrik-raw-pbf-extracts](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts), with their
  checksums.
- **Web pages, Wikipedia articles and photos**: they were collected once and are kept in the Corpus and Photos datasets.
  The first list of photo links is a private table: the Photos `index` lists those that were kept.
- **GitHub Actions**: each workflow names the commit of the actions it runs.

**The models that scored the translation benchmark.** The code did not name their versions when it scored the published
rows, on 18 and 19 December 2026. COMET-22 had last changed on 26 February 2025, MetricX-24 on 12 December 2024, mT5-XL
on 24 January 2023 and XLM-R large on 19 February 2024. The commits that `inputs.csv` lists are therefore the ones that
were read.

<!-- allowed names: benchmark-llms-landuse-relevance -->
