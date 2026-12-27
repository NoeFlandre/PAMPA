// The hero images of the PAMPA dataset cards, one per dataset, in one clean vector style (engine.mjs).
// Each dataset's scene is in scenes/<dataset>.mjs. Write one as SVG, the file the Hugging Face card shows:
//
//   npm ci && node hero.mjs <corpus|photos|assessment|inat> <output.svg>
//
// (each package's `make hero` does this). The corpus drawing shows the language and region counts of its
// published card, read from the card's headline, so the drawing and the card never disagree.
import { writeFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

import { heroSvg, labelsOf } from "./engine.mjs";
import * as assessment from "./scenes/assessment.mjs";
import * as corpus from "./scenes/corpus.mjs";
import * as inat from "./scenes/inat.mjs";
import * as photos from "./scenes/photos.mjs";

/** @import { Item, Size } from "./engine.mjs" */
/** @import { Counts } from "./scenes/corpus.mjs" */

/**
 * The scene module of each dataset.
 * @type {Record<string, { SIZE: Size, scene(counts?: Counts): Item[] }>}
 */
export const SCENES = { assessment, corpus, inat, photos };

/**
 * The items and canvas size of ``name``'s drawing; ``counts`` fills the corpus captions.
 * @type {(name: string, counts?: Counts) => { items: Item[], size: Size }}
 */
export function drawing(name, counts) {
  const scene = SCENES[name];
  if (!scene) {
    throw new Error(`no scene "${name}": one of ${Object.keys(SCENES).join(", ")}`);
  }
  return { items: scene.scene(counts), size: scene.SIZE };
}

/**
 * ``name``'s drawing as an SVG document.
 * @type {(name: string, counts?: Counts) => string}
 */
export function svg(name, counts) {
  const { items, size } = drawing(name, counts);
  return heroSvg(items, size);
}

/**
 * Every label of ``name``'s drawing, in drawing order.
 * @type {(name: string, counts?: Counts) => string[]}
 */
export const labels = (name, counts) => labelsOf(drawing(name, counts).items);

/** @type {(name: string) => Promise<Counts | undefined>} */
async function publishedCounts(name) {
  if (name !== "corpus") return undefined;
  const card = await fetch(corpus.CARD_URL);
  if (!card.ok) throw new Error(`${corpus.CARD_URL}: HTTP ${card.status}`);
  return corpus.cardCounts(await card.text());
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  const [name, output] = process.argv.slice(2);
  if (!name || !output) throw new Error("usage: node hero.mjs <corpus|photos|assessment|inat> <output.svg>");
  writeFileSync(output, svg(name, await publishedCounts(name)));
}
