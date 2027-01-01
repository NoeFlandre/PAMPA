# Pipeline

```
Geofabrik extracts ──extract──▶ polygons, with their attributes and centroids
texts/ ─────────────────────────▶ links from each text to its polygons
the release's rows ──rebuild──▶ out/data/<source>/<language>/train-*.parquet, out/polygons/shapes/, out/texts/osm/
labels, translations, vectors ─▶ labels/, embeddings/, embeddings_en/ (GPU jobs)
card-render ───────────────────▶ README.md, assets/, stac/collection.json
```

Every command and its options are on the [Commands](commands.md) page, every column on the [Tables](tables.md) page,
and the jobs on [Running on Grid'5000](grid5000.md).

## The rebuild

`pampa-corpus rebuild` makes `data/`, `polygons/shapes/`, `polygons/wikidata/` and `texts/osm/` from two inputs: the 386
[Geofabrik extracts](https://huggingface.co/datasets/NoeFlandre/osm-geofabrik-raw-pbf-extracts) and `texts/`.

- **Polygons.** One `osmium export` per extract, then three selections: a website, a description, or a Wikidata or
  Wikipedia tag. Each polygon gets its centroid and area on an equal-area plane centred on it. Extracts overlap, so a
  polygon keeps the smallest one that holds it.
- **Links.** A website's polygons are those tagged with its URL. An article's are those its fetch resolved
  (`texts/osm/wiki_links`). A description's is the polygon whose tag it is.
- **Keys.** The three tables of `texts/osm` join `polygons/shapes` on `polygon_id`: `wiki_links` has the places of each
  article, `descriptions` those of each description, and `website_links` those of each address, whether its page could be read
  or not. Up to v5.5, `wiki_links` had libosmium's area ids: twice the id of a way, or twice that of a relation plus one.
  `links.py` reads both forms, so no id is halved twice.
- **Facts.** `polygons/wikidata` has a row for each fact of the Wikidata items that a polygon's tag names, such as
  `way/123`, `instance of`, `farmhouse`. The facts are those of `texts/wikidata/facts`, which has no polygon. A code without
  a name gets the English name that other facts give it. Dates are as exact as Wikidata says, and heights are in metres.
- **Places.** A text's `polygon_ids` are sorted, and the first gives the row's region, place, name, tag and area. The country and
  continent come from the place and the Natural Earth borders.
- **Rows.** The sentences, labels, translations and vectors are the release's, keyed by `id`. Each row finds its text again
  and only its places change. Nothing is uploaded unless every row keeps its text and finds its places.
- **Files.** Shards are sorted by region, so a filter on it reads few row groups. Every folder is written as
  `train-NNNNN-of-MMMMM.parquet`, in row groups that a reader can hold: 20,000 rows for vectors, 10,000 for shapes. Shapes
  are always MultiPolygons, so GeoPandas, DuckDB and QGIS get one layer type.

`texts/` is the one input the extracts cannot give back: website pages, Wikipedia and Wikivoyage articles, Wikidata
facts and OSM descriptions, one folder per source and one row per key. Its own `README.md` on the Hub describes it.
`text-lengths` measures the texts.

Older versions were built in other ways: up to v4.0.2 from copies of three datasets
([code](https://github.com/NoeFlandre/PAMPA/tree/dd5e30d/packages/corpus)). The steps that ran once for v4.0 and v4.0.1 are at
[`bd88089`](https://github.com/NoeFlandre/PAMPA/tree/bd8808902f34cf02847ab6a97a226c7419bfe3f6/packages/corpus), with their
instructions, and those of v5.1 at
[`2a587a1`](https://github.com/NoeFlandre/PAMPA/tree/2a587a1e8cbceaaabb4ee69fdb6c78a9ff570fca/packages/corpus).

## Checking a rebuild

`pampa-corpus rebuild-check` runs the same rebuild and compares its polygons and sentences with a release. It uploads
nothing, and ends with an error if one is not as published.

```bash
pampa-corpus rebuild-check --revision v5.4 --region andorra --neighbour cataluna --neighbour midi-pyrenees
pampa-corpus rebuild-check --revision v5.4 --carried 80  # the whole Corpus: all the extracts, 150 GB of disk
```

On v5.4, the 263 polygons and 16,686 sentences of Andorra come out as published. When you read a result:

- **Neighbours.** A polygon on a border is in several extracts. Name the regions that overlap with `--neighbour`, or the
  polygons that a smaller neighbour keeps are reported as `only rebuilt`.
- **Texts that are not listed.** A text is published in the region of its first polygon, so the website of a chain of
  restaurants can be named in Andorra and published in Catalonia. Pages that could not be fetched and languages that
  are not in the Corpus are not listed either.
- **Carried texts.** 80 website pages have no polygon in the extracts and keep their published ones
  ([#307](https://github.com/NoeFlandre/PAMPA/issues/307)). `--carried` says how many to accept.
- **Models.** Labels, translations and vectors are not made again. The check shows that no sentence changes its id or
  its text, so they still belong to it.
- **Last digits.** Numbers that differ by less than one part in ten million are equal.

## Labels

A round is one labelling of the corpus: a model, a prompt and the parser that reads its output. Its name holds the
prompt's SHA-256 (`lfm25-dspark-p2fb4856`) and its folder is the model's short name.

```
labels/rounds.json                  each round's configuration and code commits
labels/<model>/decisions.parquet    one decision per sentence (yes, no, failed), joined on id
labels/<model>/raw/train-*.parquet  every output of the model
labels/agreement.json               the two rounds' agreement, where both decide
```

`label-columns` repeats each round's decision beside the sentence, as the last columns of `data/` (`label_lfm25` and
`label_gemma4`, from v5.4 on), so that a reader needs no join. Run it again when a decision changes.

`text-issues` writes the column after them, `text_issue` (from v5.5 on). It is empty for most sentences. For those of a
web page listed in `texts/website/suspect_pages/`, it says what the page showed instead of the place. The list was made
once and nothing is removed. Run the command again when the list changes. A Wikipedia text that is
only edit links gets `edit_footer`.

`crosscheck` counts these issues and the flags of the translations before each version, with the web pages of someone else
that no list names (`known_errors`). It refuses a version where one of them is clearly more common than in the last one.

`pampa_corpus.label.new` labels the sentences whose columns are empty, with both models, as the rounds did. A text that
already has a label keeps it. The published decisions stay as they are, and the new ones come after them. The new
outputs get a file of their own in `raw/`. An answer that cannot be read stays `failed`.

A new round adds a folder and never changes another ([ADR 0003](adr/0003-lfm-relevance-judge.md)). The EUNIS
and WorldCover classes of the polygons (`polygons/eunis/`, `polygons/worldcover/`) come from the Assessment package.

## Translations

`pampa_corpus.translate` fills `text_en`, `translation`, `translation_language` and `translation_flags` for the rows that
have none, with [`facebook/nllb-200-3.3B`](https://huggingface.co/facebook/nllb-200-3.3B) and the settings of the
[benchmark](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/tree/main/benchmarks/translation) that chose it: greedy,
float16, and at most 3 times the source tokens, between 32 and 1,020.

Which language a row is translated from (`translate.route`):

- English rows keep their text. Languages that NLLB lacks are `unsupported`.
- `website` sentences take GlotLID's label when it gives another language with a probability of 0.9 or more, because
  pages are labelled as a whole.
- Chinese is split into Simplified and Traditional. Serbian in Latin letters is changed to Cyrillic. `fas_Arab`,
  `ekk_Latn` and `yue_Hani` map to NLLB's codes.

Each distinct text is translated once. `wrong_language` in the flags comes from GlotLID v3 at a pinned revision, the model of
the `language` column.

`check-translations` then reads the whole `data/` and adds four flags. It changes no other value. Run it again after new
translations, because it learns from all of them:

- `invented`: the English has nothing to do with the source (`translate.invented`).
- `number_changed`, `unit_changed`, `direction_changed`: the translation is real, but a fact in it is not
  (`translate.facts`). NLLB does not know the long dash, so 1883 to 1940 becomes 18831940, nor the curly apostrophe, so
  the French "à l'est" (to the east) becomes west.

## Vectors and maps

A sentence has a vector when at least one model, LFM2.5 or Gemma, says that it is relevant
([ADR 0006](adr/0006-vectors-for-either-model.md)). `embeddings/` holds one vector per distinct text of these sentences,
keyed by `text_sha256`, and `embeddings_en/` one per distinct translation, keyed by `text_en_sha256`. The model is `microsoft/harrier-oss-v1-0.6b`, with the instruction
`Identify the land use or land cover described`. Vectors have length 1 and are stored as float16.

The two PCA maps of the card (`pca-compute`, `pca-propose`) show the sentences that LFM2.5 labelled relevant, multilingual and in English. Each
text counts once in its H3 cell of resolution 5, each cell takes the mean of its texts, and cells with fewer than 20
sentences are left out.

## Explorer

`pampa-corpus explorer-build --revision <tag or commit>` writes the data of the
[Corpus Explorer](https://huggingface.co/spaces/NoeFlandre/PAMPA-Corpus-Explorer): the map cells of every sentence that LFM2.5 labelled relevant, a
sample of about 1.5 million with its FAISS index, the mean vectors of the places, and a manifest.
`explorer-publish --folder <out>` opens two pull requests, the data on the dataset and the app on the Space. Merge the data
first, because the app reads it. Without `--folder`, only the app goes.

## Memory and disk

Every step without a GPU is written to run on a computer with 16 GB of memory.

| Step | Command | Peak memory | Measured on |
| --- | --- | ---: | --- |
| Read one extract | `rebuild` | 0.7 GB per worker | Denmark, 490 MB |
| Places and outlines of the polygons | `rebuild` | 5.7 GB | 4.8 million polygons |
| Largest table, English websites | `rebuild` | 8.1 GB | 17.0 million rows |
| Map of the raw extracts | `geofabrik-map` | 2.7 GB | 648 million polygons |
| Card numbers | `card-render`, `pca-propose` | 2.6 GB | 99 million rows |
| PCA maps | `pca-compute` | 5.8 GB | 35 million vectors |
| Explorer data | `explorer-build` | 11.0 GB | 20 million texts, 362,000 places |

The `rebuild` rows come from slices of v5.3, and the others from made-up data near the size of a release. A full rebuild on the
real files has not been run on such a computer yet. With `rebuild --workers 4`, the largest extract (Italy, 4.5 times
Denmark) fits. Close other programs before `explorer-build`, which takes about 14 minutes on 4 cores.

Disk: `rebuild` needs about 150 GB free. `card-render` and `pca-propose` download about 20 GB, `pca-compute` and
`explorer-build` about 90 GB, and `explorer-build` needs 20 GB more for its temporary files.

## The raw extracts

Geofabrik serves only current extracts. `geofabrik-fetch --out <dir>` downloads the snapshot (or some `--region`) and checks each
file's SHA-256. `extract` applies one source's selection to an extract and writes its polygons, as the three older
repositories did ([where they are](https://github.com/NoeFlandre/PAMPA/blob/main/PROVENANCE.md)):

```bash
pampa-corpus geofabrik-fetch --out pbf/ --region albania-latest
pampa-corpus extract --source website pbf/albania-latest.osm.pbf website/albania-latest.parquet
```

The three repositories did not keep the same objects: the website one kept no relation, and the Wikipedia one only
relations of two or more outer rings. The next version uses one rule for all ([ADR 0007](adr/0007-same-objects.md)).
`extract-compare` counts what that changes in an extract:

```bash
pampa-corpus extract-compare pbf/albania-latest.osm.pbf
```

`geofabrik-index` makes the dataset's `extracts.csv` again from the files and the manifests of Corpus v4.0.2:

```bash
hf download NoeFlandre/PAMPA-Corpus --repo-type dataset --revision v4.0.2 --include "sources/description/manifests/*" --local-dir corpus
pampa-corpus geofabrik-index --pbf pbf/ --manifests corpus/sources/description/manifests/ --out extracts.csv
```

`geofabrik-count` and `geofabrik-map` count each polygon once, even when several extracts hold it, and draw the map of that
dataset's card.

## Benchmarks

`benchmarks/relevance/` holds one table per level: `items`, `runs`, `scores` and `predictions`. Its README and its Pareto
chart are made from `runs.parquet`, in seconds:

```bash
hf download NoeFlandre/PAMPA-Corpus --repo-type dataset --include "benchmarks/relevance/runs.parquet" --local-dir hub
pampa-corpus relevance-card hub/benchmarks/relevance
pampa-corpus relevance-pareto --out pareto.png
```

`benchmarks/translation/` is made by the `benchmark-*` commands: plan, translate (GPU), score with COMET-22 and MetricX-24 (GPU),
then join the rows and open a pull request.
