// Tests for the hero drawings: run with `npm test`.
import assert from "node:assert/strict";
import { test } from "node:test";

import { STYLE, tint } from "./engine.mjs";
import { SCENES, drawing, labels, svg } from "./hero.mjs";
import { cardCounts } from "./scenes/corpus.mjs";

const COUNTS = { languages: "88", regions: "386" };
const HEADLINE =
  "**99,887,086 sentences in 88 languages about 2,603,270 places of OpenStreetMap.** Each sentence ...";
const METHOD =
  "1. **Places.** [osmium](https://osmcode.org/libosmium/) takes the polygons from the 386 " +
  "[Geofabrik](https://download.geofabrik.de) extracts of OpenStreetMap.";
const NAMES = Object.keys(SCENES);

for (const name of NAMES) {
  test(`${name}: the drawing is the same on every run`, () => {
    assert.equal(svg(name, COUNTS), svg(name, COUNTS));
  });

  test(`${name}: the canvas has the scene's size`, () => {
    const { width, height } = SCENES[name].SIZE;
    assert.match(svg(name, COUNTS), new RegExp(`viewBox="0 0 ${width} ${height}"`));
  });

  test(`${name}: every label is written`, () => {
    const drawn = svg(name, COUNTS);
    for (const label of labels(name, COUNTS)) {
      assert.ok(drawn.includes(`>${label.replaceAll("&", "&amp;")}<`), label);
    }
  });

  test(`${name}: the font travels inside the file`, () => {
    assert.match(svg(name, COUNTS), /@font-face\{font-family:"Fira Sans";[^}]*base64,/);
  });

  test(`${name}: the drawing is in the project's green on white`, () => {
    const drawn = svg(name, COUNTS);
    assert.match(drawn, /<rect width="\d+" height="\d+" fill="#ffffff"\/>/);
    assert.ok(drawn.includes(`"${tint(STYLE.fills.text)}"`));
  });
}

test("an unknown dataset is an error", () => {
  assert.throws(() => drawing("nope"), /no scene "nope"/);
});

test("corpus: the pipeline names its places, sources, steps, models and output", () => {
  for (const label of [
    "OSM polygons",
    "websites",
    "descriptions",
    "Wikipedia",
    "sentences",
    "LFM2.5 · Gemma",
    "NLLB · Harrier",
    "on the Hub",
  ]) {
    assert.ok(labels("corpus", COUNTS).includes(label), label);
  }
});

test("corpus: the counts are read from the card's headline", () => {
  const alt = "![… split into sentences in 85 languages; …](assets/pipeline.png)";
  assert.deepEqual(
    cardCounts(`# PAMPA-Corpus\n\n${alt}\n\n${HEADLINE}\n\n## How it is made\n\n${METHOD}\n`),
    COUNTS,
  );
});

test("corpus: a card without the counts is an error, not a silent drawing", () => {
  assert.throws(() => cardCounts("# PAMPA-Corpus\n"), /headline/);
  assert.throws(() => cardCounts(`# PAMPA-Corpus\n\n${HEADLINE}\n`), /extracts/);
});

test("corpus: the drawing shows the card's language and region counts", () => {
  const all = labels("corpus", { languages: "1,234", regions: "56" });
  assert.ok(all.includes("1,234 languages"));
  assert.ok(all.includes("56 regions"));
});

test("photos: the pipeline names its sources, steps, models and output", () => {
  for (const label of [
    "photo links",
    "stored photos",
    "deduplicated · capped",
    "SigLIP2",
    "Gemma · LFM3-VL",
    "Harrier",
    "on the Hub",
  ]) {
    assert.ok(labels("photos").includes(label), label);
  }
});

test("assessment: the eval names its texts, methods, maps and score, in bold labels only", () => {
  assert.deepEqual(labels("assessment"), [
    "sentences",
    "captions",
    "LLM",
    "k-NN",
    "vs",
    "EUNIS · WorldCover",
    "F1 ± 95% CI",
  ]);
});

test("inat: the filtering names its source, cap, model, threshold and output", () => {
  assert.deepEqual(labels("inat"), [
    "iNaturalist",
    "73M photos",
    "H3 cells",
    "≤ 1,000 per cell",
    "SigLIP2",
    "landscape score",
    "score ≥ t",
    "2.2M at 0.04",
    "on the Hub",
    "all · subsets · embeddings",
  ]);
});
