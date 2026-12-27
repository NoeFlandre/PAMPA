# Figures

Every figure of the PAMPA report, with the code that draws it: vector diagrams of the pipelines and of the
assessment, and the charts and maps, drawn by the packages. All of them read the releases of the datasets that
`releases.csv` names.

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
| `evals_knn_llm.pdf` | `preprint/evals_knn_llm.pdf` | `preprint/assessment.py` |
| `evals_landuse_translation.pdf` | `preprint/evals_landuse_translation.pdf` | `preprint/assessment.py` |
| `histogram_captioner_agreement.pdf` | `preprint/histogram_captioner_agreement.pdf` | `preprint/photos.py` |
| `mosaic_wikimedia.jpg` | not committed, see below | `preprint/photos.py` |
| `translation_pareto.pdf` | `preprint/translation_pareto.pdf` | `preprint/corpus.py` |

*Table: each figure of the report in the order it appears, the file in this folder it is a copy of, and how
to draw it again.*

The captioning appendix (`caption-example/`) is LaTeX, not a figure, and is described at the end.

## When the data changes

1. Set the new tag and commit in `releases.csv`.
2. Read the numbers of the diagrams again, then draw them:
   ```bash
   cd figures
   uv run --project ../packages/assessment --with ../packages/photos python read_data.py   # 2 minutes
   npm ci && npm run render
   ```
3. Run the script of `preprint/` that reads the dataset (see [Charts and maps](#charts-and-maps)), and
   `caption-example/build.py` for the Photos.
4. Look at each figure that changed. The report holds copies of them.

`make figures` at the root checks this on every pull request, without the Hub. It fails when:

- a diagram is not what its code and `numbers.json` draw,
- `numbers.json`, `teaser/data.json`, a chart or the appendix comes from another release than `releases.csv`,
- a setting on a diagram (the photos per cell, the 10% threshold, the size of the sample...) is not the one the
  packages apply,
- a chart is not the file its script drew (`preprint/drawn.json` holds the SHA-256 of each).

Every night, `releases.py` also fails when a dataset has a newer release than `releases.csv`.

The checks do not draw the charts, which needs tens of GB. After a change to the drawing code of a package, run
its script again.

## Diagrams

Flat vector diagrams in the pampas green palette with thin strokes, set in the
[Fira Sans](https://fonts.google.com/specimen/Fira+Sans) font (SIL Open Font License), rendered to PDF and SVG
(vector, font embedded). All are 454 pt wide.

| folder | shows |
|---|---|
| `corpus-pipeline/` | an OpenStreetMap polygon, its websites, Wikipedia / Wikivoyage articles and description tags, their languages, the sentences with their two relevance labels and English translation, and an embedding for the relevant ones |
| `photos-pipeline/` | photos from eight platforms, capped at 1,000 per platform in each H3 cell, then a SigLIP2 embedding and landscape score, and a Gemma and an LFM caption, each embedded by Harrier |
| `ground-truth/` | a sentence takes every class covering at least 10% of its polygon; a photo takes the class of the pixel under it |
| `assessment/` | four figures: the nearest-neighbour vote, round-robin sampling over H3 cells, the held-out regions and where each method takes its neighbours, and the fair pairs of text groups |
| `teaser/` | one real place: its OpenStreetMap polygon, a German Wikipedia sentence with its English translation and both relevance labels, a photo taken inside the polygon with its Gemma and LFM captions, and the EUNIS / WorldCover labels of the polygon and of the photo's pixel |

*Table: one row per folder and what it shows.*

Each folder holds `design.js`, a module whose `FIGURES` maps each file name to the function that draws it, and the
rendered PDF and SVG. `lib.js` holds the shared palette, shapes, text and icon helpers. `read_data.py` writes the
numbers the diagrams show: `numbers.json` (counts of the releases, and settings read from the packages' code) and
`teaser/data.json`. The small examples drawn (the five neighbours, the class mixes, the cells) are made up.

## Rebuild

Needs Node 18+ and Google Chrome 140+ (`CHROME=/path/to/chrome` if it is not at `/usr/bin/google-chrome`).

```bash
cd figures
npm ci
npm run render                     # every diagram, as PDF and SVG
node render.mjs photos-pipeline    # the diagrams of one folder
npm run check                      # draws nothing, fails when a committed diagram is out of date
```

A rebuild draws the same shapes. Only the PDF dates change. The title of each PDF is the SHA-256 of the SVG drawn
with it, which is how the check sees a PDF left behind.

## Charts and maps

`preprint/` holds the report's charts and maps and the scripts that draw them. Each script runs in the
environment of one package and calls that package's own code, the code that draws the dataset cards, with the
report's two changes: no chart title and no line of text under a map's colour scale, since the captions say
both. Charts are vector PDF. On maps, text, lines and the colour scale are vector and the dense layers of H3
cells are pixels at 200 dpi, about 370 dpi at the width of a printed page.

| script | package | reads | figures |
|---|---|---|---|
| `corpus.py` | `corpus` | PAMPA-Corpus: `data/`, `labels/lfm25/decisions.parquet`, `polygons/shapes/`, `benchmarks/` | maps of all and of land-use sentences, languages, areas, both Pareto charts |
| `photos.py` | `photos` | PAMPA-Photos: `captions/`, `index/`, `caption_embeddings/`, the Wikimedia mosaic | captioned photos map, caption agreement histogram, mosaic |
| `assessment.py` | `assessment` | PAMPA-Assessment: the score and split files | land-use and translation chart, held-out regions, k chart |
| `extracts.py` | `corpus` | per-cell counts of the Geofabrik extracts, from `pampa-corpus geofabrik-map` | extracts map |

*Table: the scripts of `preprint/`, the package environment each runs in, the dataset it reads, and what it draws.*

```bash
cd figures/preprint
uv run --project ../../packages/corpus python corpus.py          # about 17 GB, 3 minutes
uv run --project ../../packages/photos python photos.py          # about 36 GB, 10 minutes
uv run --project ../../packages/assessment python assessment.py  # a few MB, 1 minute
uv run --project ../../packages/corpus --with pytest pytest
```

Each script downloads what it reads once, into a temporary folder it removes at the end. The times are those of a
4-core machine with 16 GB of memory. The Assessment charts and the Photos map use the
[Inter](https://rsms.me/inter/) font, which must be installed. `style.py` sets both fonts on top of
Matplotlib's defaults, so a local `matplotlibrc` changes nothing.

The rebuilt PDFs draw the same pixels as the report's copies at 100 dpi, except the two Corpus maps, whose cells
are now drawn in a fixed order (by H3 cell) and so differ from the report's copies only along some cell edges.

The extracts map counts every polygon of the 386 PBF extracts (83 GB), so the counts are made on Grid'5000 first,
one job per batch of extracts, then gathered in one small file (`pampa_corpus.geofabrik`). Those counts were not kept after the report's map was
drawn, so the committed `pbf_extracts_polygons_map.pdf` is the report's copy: its layer of cells is the image of
the extracts card (`assets/polygons_map.png`, v1.4), in the frame of the same map with its colour scale drawn
again as vectors. `extracts.py` draws it in full from that file, once a new count has made it.

`mosaic_wikimedia.jpg` is not committed: it is a grid of Wikimedia Commons photos, each under its own licence,
which the PAMPA-Photos dataset stores with the photo (`license`). It is published on the PAMPA-Photos card
(`assets/mosaics/wikimedia.jpg`). `photos.py` downloads it and saves it again as a lighter JPEG
(quality 85, progressive), the report's copy byte for byte.

## The captioning appendix

`caption-example/build.py` writes `caption-example/appendix.tex`, the LaTeX of the report's captioning appendix:
the caption prompt (read from `packages/photos/src/pampa_photos/caption/prompts/caption-v2.md`) and the teaser photo with
its Gemma and LFM captions in full (read from PAMPA-Photos). It needs the `promptbox`
tcolorbox of the report, and the teaser photo as `assets/caption_example_photo.jpg`.

```bash
cd figures/caption-example
uv run --script build.py                                  # rewrites appendix.tex
uv run --with pytest --with duckdb pytest test_build.py   # tests, no Hub access
```

## The teaser example

`read_data.py` reads the values of `teaser/` from the published datasets into `teaser/data.json`:

| element | source |
|---|---|
| polygon, shape, area | [PAMPA-Corpus](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus) `polygons/shapes`, `way/330756627` (Naturschutzgebiet Süderlügumer Binnendünen, 405,121 m²) |
| polygon labels | Corpus `polygons/eunis` (S42 Dry heath, 83.7%) and `polygons/worldcover` (Grassland, 90.0%) |
| sentence, translation | Corpus `data/wikipedia/deu_Latn`, id `cf031fdc568c1f4075af86b5f7ecba4d` ([de.wikipedia oldid 267741215](https://de.wikipedia.org/w/index.php?oldid=267741215)), NLLB-200 translation as stored |
| relevance labels | Corpus `labels/lfm25` and `labels/gemma4`: both `yes`, written in `design.js` |
| photo, captions | [PAMPA-Photos](https://huggingface.co/datasets/NoeFlandre/PAMPA-Photos) `wikimedia/05da6bea8a9e743a` (54.8722 N, 8.92917 E, inside the polygon, no quality flag set); caption excerpts quoted verbatim from `captions/gemma4` and `captions/lfm3_vl` |
| photo pixel labels | [PAMPA-Assessment](https://huggingface.co/datasets/NoeFlandre/PAMPA-Assessment) photo ground truth: S42 and GRASSLAND |

*Table: where each element of the teaser comes from.*

### Licences of the teaser

`teaser/photo.jpg` is [*Schleswig-Holstein, Süderlügum, Naturschutzgebiet Süderlügumer Binnendünen NIK
2082.jpg*](https://commons.wikimedia.org/wiki/File:Schleswig-Holstein,_S%C3%BCderl%C3%BCgum,_Naturschutzgebiet_S%C3%BCderl%C3%BCgumer_Binnend%C3%BCnen_NIK_2082.jpg)
by Nightflyer (own work, Wikimedia Commons), [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/),
shown resized as stored in the photos dataset. The sentence comes from German Wikipedia, CC BY-SA 4.0. So
`teaser/photo.jpg` and `teaser/figure.{pdf,svg}` are under CC BY-SA 4.0, not the repository's MIT licence.
`teaser/design.js` is MIT like the rest of the code. The polygon is © OpenStreetMap contributors (ODbL). The
labels derive from the EUNIS habitat maps (CC BY 4.0) and ESA WorldCover 2021 (CC BY 4.0).
