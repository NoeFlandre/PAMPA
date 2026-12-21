# Hero images

The pipeline drawing at the top of each PAMPA dataset card, a flat vector SVG in the project's colours (its
pampas green `#4e7a2c` in three shades, on white) with thin strokes and the Fira Sans font (SIL OFL), embedded,
so the cards read as a set and match the report's diagrams.

| File | What it holds |
|---|---|
| `engine.mjs` | the style, the shapes a scene is made of, and the SVG writing |
| `scenes/corpus.mjs`, `scenes/photos.mjs`, `scenes/assessment.mjs`, `scenes/inat.mjs` | each dataset's drawing |
| `hero.mjs` | the command line: `node hero.mjs <corpus\|photos\|assessment\|inat> <output.svg>` |
| `hero.test.mjs` | every drawing is deterministic, names its steps and embeds its font |

Each dataset package renders its own with `make hero`, which runs the tests and writes the SVG it ships:

| Package | SVG |
|---|---|
| corpus | `src/pampa_corpus/publish/assets/hero.svg` |
| photos | `dataset/assets/pipeline.svg` |
| assessment | `src/pampa_assessment/assets/pipeline.svg` |

The `inat` drawing is the hero of [NoeFlandre/inat-landscape-filtering](https://huggingface.co/datasets/NoeFlandre/inat-landscape-filtering), whose code is archived: render it with `node hero.mjs inat inat.svg`, keep it here as `inat.svg`, and upload it to the card's `assets/hero.svg` (and to `sources/inaturalist/assets/hero.svg` of PAMPA-Photos, which copies that card) through Hub pull requests.

```bash
cd packages/common/tools/hero
npm ci
npm test                                  # no browser, no network
node hero.mjs photos /tmp/pipeline.svg
```

The corpus drawing shows the language and region counts of the
[published card](https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus), read from its headline and from the number
of Geofabrik extracts its method names, so its build
needs network access. Rebuild it after a card refresh that changes them. Change a drawing in its scene file and
commit the new SVG with it.
