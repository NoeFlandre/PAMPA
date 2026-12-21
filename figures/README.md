# Figures

Every figure of the PAMPA report, with the code that draws it: hand-drawn diagrams of the pipelines and of the
assessment, and the charts and maps, drawn by the packages from pinned releases of the datasets.

## The report's figures

| report file | drawn in | rebuild |
|---|---|---|
| `teaser_diagram.pdf` | `teaser/figure.pdf` | `node render.mjs teaser` |
| `corpus_pipeline.pdf` | `corpus-pipeline/figure.pdf` | `node render.mjs corpus-pipeline` |
| `pbf_extracts_polygons_map.pdf` | `preprint/pbf_extracts_polygons_map.pdf` | `preprint/extracts.py`, after a Grid'5000 count |
| `areas.pdf` | `preprint/areas.pdf` | `preprint/corpus.py` |
| `languages.pdf` | `preprint/languages.pdf` | `preprint/corpus.py` |
| `map_with_text_regardless_labels.pdf` | `preprint/map_with_text_regardless_labels.pdf` | `preprint/corpus.py` |
| `pareto-frontier.pdf` | `preprint/pareto-frontier.pdf` | `preprint/corpus.py` |
| `map_landuse_LFM.pdf` | `preprint/map_landuse_LFM.pdf` | `preprint/corpus.py` |
| `photos_pipeline.pdf` | `photos-pipeline/figure.pdf` | `node render.mjs photos-pipeline` |
| `photos_caption_counts.pdf` | `preprint/photos_caption_counts.pdf` | `preprint/photos.py` |
| `ground_truth.pdf` | `ground-truth/figure.pdf` | `node render.mjs ground-truth` |
| `assessment_knn_vote.pdf` | `assessment/assessment_knn_vote.pdf` | `node render.mjs assessment` |
| `assessment_round_robin.pdf` | `assessment/assessment_round_robin.pdf` | `node render.mjs assessment` |
| `assessment_heldout_knn.pdf` | `assessment/assessment_heldout_knn.pdf` | `node render.mjs assessment` |
| `evals_heldout_regions.pdf` | `preprint/evals_heldout_regions.pdf` | `preprint/assessment.py` |
| `assessment_fair_pairs.pdf` | `assessment/assessment_fair_pairs.pdf` | `node render.mjs assessment` |
| `evals_knn_llm.pdf` | `knn-by-k/figure.pdf` | `knn-by-k/build.py` |
| `evals_landuse_translation.pdf` | `preprint/evals_landuse_translation.pdf` | `preprint/assessment.py` |
| `histogram_captioner_agreement.pdf` | `preprint/histogram_captioner_agreement.pdf` | `preprint/photos.py` |
| `mosaic_wikimedia.jpg` | not committed, see below | `preprint/photos.py` |
| `translation_pareto.pdf` | `preprint/translation_pareto.pdf` | `preprint/corpus.py` |

*Table: each figure of the report in the order it appears, the file in this folder it is a copy of, and how
to draw it again.*

The captioning appendix (`caption-example/`) is LaTeX, not a figure, and is described at the end.

## Diagrams

Hand-drawn diagrams made with [rough.js](https://roughjs.com) and the
[Kalam](https://fonts.google.com/specimen/Kalam) font (SIL Open Font License), rendered to PDF (vector, font
embedded), SVG and PNG. All are 454 pt wide.

| folder | shows | design |
|---|---|---|
| `corpus-pipeline/` | an OpenStreetMap polygon, its websites, Wikipedia / Wikivoyage articles and description tags, their languages, the sentences with their two relevance labels and English translation, and an embedding for the relevant ones | `D_example` |
| `photos-pipeline/` | photos from eight platforms, capped at 1,000 per platform in each H3 cell, then a SigLIP2 embedding and landscape score, and a Gemma and an LFM caption, each embedded by Harrier | `E_final` |
| `ground-truth/` | a sentence takes every class covering at least 10% of its polygon; a photo takes the class of the pixel under it | `B_two_panels` |
| `assessment/` | four figures: the nearest-neighbour vote, round-robin sampling over H3 cells, the held-out regions and where each method takes its neighbours, and the fair pairs of text groups | see `FINAL` |
| `teaser/` | one real place: its OpenStreetMap polygon, a German Wikipedia sentence with its English translation and both relevance labels, a photo taken inside the polygon with its Gemma and LFM captions, and the EUNIS / WorldCover labels of the polygon and of the photo's pixel | `A_map_left` |

*Table: one row per folder, what it shows, and the design in its `design.js` that `figure.*` is drawn from.*

Each folder holds `design.js`, with every design tried as a function of `DESIGNS` and `FINAL` naming the one
used, and the rendered `figure.pdf`, `figure.svg` and `figure.png`. In `assessment/`, `FINAL` maps each of its
four files to its design. `lib.js` holds the shared palette, text and icon
helpers. The numbers on the figures are written in `design.js`: change them there when the data changes.

## Rebuild

Needs Node 18+ and Google Chrome (`CHROME=/path/to/chrome` if it is not at `/usr/bin/google-chrome`).

```bash
cd figures
npm ci
npm run render                             # every diagram, as PDF, SVG and PNG
node render.mjs photos-pipeline --all      # every design of one figure, into photos-pipeline/out/
```

Rough strokes are seeded, so a rebuild draws the same strokes. Only the PDF dates and PNG anti-aliasing change.

## Charts and maps

`preprint/` holds the report's charts and maps and the scripts that draw them. Each script runs in the
environment of one package and calls that package's own code, the code that draws the dataset cards, with the
report's two changes: no chart title and no line of text under a map's colour scale, since the captions say
both. Charts are vector PDF. On maps, text, lines and the colour scale are vector and the dense layers of H3
cells are pixels at 200 dpi, about 370 dpi at the width of a printed page.

| script | package | reads | figures |
|---|---|---|---|
| `corpus.py` | `corpus` | PAMPA-Corpus v5.2 (`2b84dee`): `data/`, `labels/lfm25/decisions.parquet`, `polygons/shapes/`, `benchmarks/` | maps of all and of land-use sentences, languages, areas, both Pareto charts |
| `photos.py` | `photos` | PAMPA-Photos v4.1.3 (`2103c40`): `captions/`, `index/`, `caption_embeddings/`, the Wikimedia mosaic | captioned photos map, caption agreement histogram, mosaic |
| `assessment.py` | `assessment` | PAMPA-Assessment v2.2 (`f5cac72`): the score and split files | land-use and translation chart, held-out regions |
| `extracts.py` | `corpus` | per-cell counts of the Geofabrik extracts, from `pampa-corpus geofabrik-count` | extracts map |

*Table: the scripts of `preprint/`, the package environment each runs in, the pinned release it reads, and what
it draws.*

```bash
cd figures/preprint
uv run --project ../../packages/corpus python corpus.py          # about 17 GB, 3 minutes
uv run --project ../../packages/photos python photos.py          # about 36 GB, 10 minutes
uv run --project ../../packages/assessment python assessment.py  # a few MB, 1 minute
uv run --project ../../packages/corpus --with pytest pytest test_preprint.py
```

Each script downloads what it reads once, into a temporary folder it removes at the end. The times are those of a
4-core machine with 16 GB of memory. The Assessment charts and the Photos map use the
[Inter](https://rsms.me/inter/) font, which must be installed. `style.py` sets both fonts on top of
Matplotlib's defaults, so a local `matplotlibrc` changes nothing.

The rebuilt PDFs draw the same pixels as the report's copies at 100 dpi, except the two Corpus maps, whose cells
are now drawn in a fixed order (by H3 cell) and so differ from the report's copies only along some cell edges.

The extracts map counts every polygon of the 386 PBF extracts (83 GB), so the counts are made on Grid'5000 first,
one job per batch of extracts (`pampa_corpus.geofabrik`). Those counts were not kept after the report's map was
drawn, so the committed `pbf_extracts_polygons_map.pdf` is the report's copy: its layer of cells is the image of
the extracts card (`assets/polygons_map.png`, v1.4), in the frame of the same map with its colour scale drawn
again as vectors. `extracts.py` draws it in full from a new count.

`mosaic_wikimedia.jpg` is not committed: it is a grid of Wikimedia Commons photos, each under its own licence,
which the PAMPA-Photos dataset stores with the photo (`license`). It is published on the PAMPA-Photos card
(`assets/mosaics/wikimedia.jpg`). `photos.py` downloads it at v4.1.3 and saves it again as a lighter JPEG
(quality 85, progressive), the report's copy byte for byte.

## The captioning appendix

`caption-example/build.py` writes `caption-example/appendix.tex`, the LaTeX of the report's captioning appendix:
the caption prompt (read from `packages/photos/src/pampa_photos/prompts/caption-v2.md`) and the teaser photo with
its Gemma and LFM captions in full (read from PAMPA-Photos at a pinned revision). It needs the `promptbox`
tcolorbox of the report, and the teaser photo as `assets/caption_example_photo.jpg`.

```bash
cd figures/caption-example
uv run --script build.py                                  # rewrites appendix.tex
uv run --with pytest --with duckdb pytest test_build.py   # tests, no Hub access
```

## The k chart

`knn-by-k/build.py` draws the k chart of the report: level-1 micro and macro F1 of each eval's best pool against
the number of neighbours k, the same chart as `assets/results/by_k.png` on the Assessment card (`by_k_chart` in
`packages/assessment`). It reads the score files of PAMPA-Assessment at a pinned revision and writes
`knn-by-k/figure.pdf` (vector, Inter embedded as Type 3) and `knn-by-k/figure.png`.

```bash
cd figures/knn-by-k
uv run --project ../../packages/assessment python build.py
```

## The teaser example

Every value on `teaser/` was read from the published datasets with DuckDB over `hf://` (2026-12-12):

| element | source |
|---|---|
| polygon, shape, area | [PAMPA-Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) v4.0 `polygons/shapes`, `way/330756627` (Naturschutzgebiet Süderlügumer Binnendünen, 405,121 m²) |
| polygon labels | Corpus v4.0 `polygons/eunis` (S42 Dry heath, 83.7%) and `polygons/worldcover` (Grassland, 90.0%) |
| sentence, translation | Corpus v4.0 `data/wikipedia/deu_Latn`, id `cf031fdc568c1f4075af86b5f7ecba4d` ([de.wikipedia oldid 267741215](https://de.wikipedia.org/w/index.php?oldid=267741215)), NLLB-200 translation as stored |
| relevance labels | Corpus v4.0 `labels/lfm25` and `labels/gemma4`: both `yes` |
| photo, captions | [PAMPA-Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) v3.0, `wikimedia/05da6bea8a9e743a` (54.8722 N, 8.92917 E, inside the polygon, no quality flag set); caption excerpts quoted verbatim from `captions/gemma4` and `captions/lfm3_vl` |
| photo pixel labels | [PAMPA-Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) v1.3 photo ground truth: S42 and GRASSLAND |

*Table: where each element of the teaser comes from.*

### Licences of the teaser

`teaser/photo.jpg` is [*Schleswig-Holstein, Süderlügum, Naturschutzgebiet Süderlügumer Binnendünen NIK
2082.jpg*](https://commons.wikimedia.org/wiki/File:Schleswig-Holstein,_S%C3%BCderl%C3%BCgum,_Naturschutzgebiet_S%C3%BCderl%C3%BCgumer_Binnend%C3%BCnen_NIK_2082.jpg)
by Nightflyer (own work, Wikimedia Commons), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
shown resized as stored in the photos dataset. The sentence comes from German Wikipedia, CC BY-SA 4.0. So
`teaser/photo.jpg` and `teaser/figure.{pdf,svg,png}` are under CC BY-SA 4.0, not the repository's MIT licence.
`teaser/design.js` is MIT like the rest of the code. The polygon is © OpenStreetMap contributors (ODbL). The
labels derive from the EUNIS habitat maps (CC BY 4.0) and ESA WorldCover 2021 (CC BY 4.0).
