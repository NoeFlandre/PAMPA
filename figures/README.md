# Figures

Hand-drawn diagrams of the PAMPA pipelines, made with [rough.js](https://roughjs.com) and the
[Kalam](https://fonts.google.com/specimen/Kalam) font (SIL Open Font License), rendered to PDF (vector, font
embedded), SVG and PNG. All are 454 pt wide.

| folder | shows | design |
|---|---|---|
| `corpus-pipeline/` | an OpenStreetMap polygon, its websites, Wikipedia / Wikivoyage articles and description tags, their languages, the sentences with their two relevance labels and English translation, and an embedding for the relevant ones | `D_example` |
| `photos-pipeline/` | photos from eight platforms, capped at 1,000 per platform in each H3 cell, then a SigLIP2 embedding and landscape score, and a Gemma and an LFM caption, each embedded by Harrier | `E_final` |
| `ground-truth/` | a sentence takes every class covering at least 10% of its polygon; a photo takes the class of the pixel under it | `B_two_panels` |
| `teaser/` | one real place: its OpenStreetMap polygon, a German Wikipedia sentence with its English translation and both relevance labels, a photo taken inside the polygon with its Gemma and LFM captions, and the EUNIS / WorldCover labels of the polygon and of the photo's pixel | `A_map_left` |

*Table: one row per figure, what it shows, and the design in its `design.js` that `figure.*` is drawn from.*

Each folder holds `design.js` (every design tried, as functions of `DESIGNS`; `FINAL` names the one used) and
the rendered `figure.pdf`, `figure.svg` and `figure.png`. `lib.js` holds the shared palette, text and icon
helpers. The numbers on the figures are written in `design.js`: change them there when the data changes.

## Rebuild

Needs Node 18+ and Google Chrome (`CHROME=/path/to/chrome` if it is not at `/usr/bin/google-chrome`).

```bash
cd figures
npm ci
npm run render                             # every figure.{pdf,svg,png}
node render.mjs photos-pipeline --all      # every design of one figure, into photos-pipeline/out/
```

Rough strokes are seeded, so a rebuild draws the same strokes; only the PDF dates and PNG anti-aliasing change.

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
`teaser/photo.jpg` and `teaser/figure.{pdf,svg,png}` are under CC BY-SA 4.0, not the repository's MIT licence;
`teaser/design.js` is MIT like the rest of the code. The polygon is © OpenStreetMap contributors (ODbL); the
labels derive from the EUNIS habitat maps (CC BY 4.0) and ESA WorldCover 2021 (CC BY 4.0).
