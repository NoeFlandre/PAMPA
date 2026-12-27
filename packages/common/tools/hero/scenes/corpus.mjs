// The scene of the dataset card's hero image: the whole pipeline in flat vector icons.
//
// OpenStreetMap polygons link to websites, `description` tags and Wikipedia /
// Wikivoyage articles; their text is split into sentences in many languages, two LLMs
// label each sentence for land-use relevance, NLLB translates it to English and
// Harrier embeds the relevant ones, and the corpus lands on the Hub, each sentence tied to its polygon.
// The language and region counts are the published card's, read from its headline and from
// the number of Geofabrik extracts its method names, so the drawing and the card never disagree.
import { arrow, box, caption, dot, ellipse, line, polygon, title } from "../engine.mjs";

/** @import { Icon, Item, Point } from "../engine.mjs" */

/** @typedef {{ languages: string, regions: string }} Counts the card's counts, as it writes them */

/** The published card, which gives the counts the drawing shows. */
export const CARD_URL = "https://huggingface.co/datasets/NoeFlandre/PAMPA-Corpus/raw/main/README.md";
export const SIZE = { width: 1460, height: 420 };

// --- Icons: (x, y) is the top-left corner of each ----------------------------

// An OpenStreetMap way: a closed polygon with its nodes.
/** @type {Point[]} */
const POLYGON = [
  [10, 40],
  [70, 0],
  [130, 30],
  [118, 110],
  [50, 130],
  [0, 95],
];
/** @type {Icon} */
const polygonIcon = (x, y) => [
  polygon(
    POLYGON.map(([dx, dy]) => [x + dx, y + dy]),
    "truth",
  ),
  ...POLYGON.map(([dx, dy]) => dot(x + dx, y + dy, 12)),
];

/** @type {Icon} */
const websiteIcon = (x, y) => [
  box(x, y, 100, 76, "text"),
  box(x + 10, y + 22, 80, 44, "paper"),
  ...[14, 28, 42].map((dx) => ellipse(x + dx, y + 11, 8, 8, "paper", { solid: true })),
];

/** @type {Icon} */
const tagIcon = (x, y) => [
  polygon(
    [
      [x, y + 38],
      [x + 30, y + 4],
      [x + 100, y + 4],
      [x + 100, y + 72],
      [x + 30, y + 72],
    ],
    "text",
  ),
  ellipse(x + 28, y + 38, 16, 16, "paper", { solid: true }),
  ...[0, 1].map((k) =>
    line(
      [
        [x + 48, y + 28 + k * 20],
        [x + 88, y + 28 + k * 20],
      ],
      2,
    ),
  ),
];

/** @type {Icon} */
const bookIcon = (x, y) => [
  polygon(
    [
      [x, y + 8],
      [x + 50, y + 18],
      [x + 50, y + 80],
      [x, y + 70],
    ],
    "text",
  ),
  polygon(
    [
      [x + 50, y + 18],
      [x + 100, y + 8],
      [x + 100, y + 70],
      [x + 50, y + 80],
    ],
    "text",
  ),
];

/** @type {Icon} */
const sentencesIcon = (x, y) => [
  box(x, y, 96, 120, "text"),
  box(x + 14, y + 16, 68, 88, "paper"),
  ...[0, 1, 2, 3].map((k) =>
    line(
      [
        [x + 24, y + 34 + k * 17],
        [x + 72 - (k === 3 ? 20 : 0), y + 34 + k * 17],
      ],
      2,
    ),
  ),
];

/** @type {Icon} */
const bubbleIcon = (x, y) => [
  polygon(
    [
      [x + 40, y + 88],
      [x + 28, y + 122],
      [x + 72, y + 92],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 55, 150, 100, "predict"),
  ...[-30, 0, 30].map((dx) => dot(x + 75 + dx, y + 55)),
];

/** @type {Icon} */
const vectorIcon = (x, y) => [
  box(x + 20, y, 110, 100, "paper"),
  ...[30, 75, 50, 90, 20, 60].map((w, k) => box(x + 30, y + 10 + k * 14, w, 10, "predict", { solid: true })),
];

/** @type {Icon} */
const hubIcon = (x, y) => [
  box(x, y + 20, 150, 110, "score"),
  ellipse(x + 75, y + 130, 150, 40, "score"),
  ellipse(x + 75, y + 20, 150, 40, "paper"),
  line(
    [
      [x, y + 65],
      [x + 150, y + 65],
    ],
    1.6,
  ),
];

/**
 * The scene, with the card's ``languages`` and ``regions`` counts in its captions.
 * @type {(counts: Counts) => Item[]}
 */
export function scene({ languages, regions }) {
  return [
    // The places, and the three kinds of text linked to them.
    ...polygonIcon(25, 140),
    title(90, 320, "OSM polygons"),
    caption(90, 348, `${regions} regions`),
    line([
      [170, 210],
      [205, 210],
    ]),
    dot(205, 210),
    arrow([
      [205, 210],
      [225, 100],
      [255, 75],
    ]),
    arrow([
      [205, 210],
      [255, 210],
    ]),
    arrow([
      [205, 210],
      [225, 320],
      [255, 345],
    ]),
    ...websiteIcon(270, 35),
    title(450, 68, "websites"),
    caption(450, 96, "fetched pages"),
    ...tagIcon(270, 172),
    title(450, 206, "descriptions"),
    caption(450, 234, "OSM tags"),
    ...bookIcon(270, 302),
    title(450, 346, "Wikipedia"),
    caption(450, 374, "and Wikivoyage"),
    // Every text is split into sentences, in its language.
    arrow([
      [540, 75],
      [600, 120],
      [640, 175],
    ]),
    arrow([
      [550, 215],
      [640, 215],
    ]),
    arrow([
      [540, 355],
      [600, 310],
      [640, 255],
    ]),
    ...sentencesIcon(660, 150),
    title(708, 310, "sentences"),
    caption(708, 338, `${languages} languages`),
    // Two LLMs label each sentence; NLLB translates it, Harrier embeds the relevant ones.
    arrow([
      [775, 210],
      [835, 210],
    ]),
    ...bubbleIcon(850, 150),
    title(925, 310, "LFM2.5 · Gemma"),
    caption(925, 338, "land use? yes · no"),
    arrow([
      [1010, 210],
      [1070, 210],
    ]),
    ...vectorIcon(1065, 160),
    title(1130, 310, "NLLB · Harrier"),
    caption(1130, 338, "English · embeddings"),
    arrow([
      [1210, 210],
      [1260, 210],
    ]),
    ...hubIcon(1275, 140),
    title(1350, 330, "on the Hub"),
    caption(1350, 358, "tied to its polygon"),
  ];
}

/**
 * The ``languages`` count of a card's ``markdown``, from its bold headline, and its ``regions`` count, the
 * Geofabrik extracts its method takes the polygons from.
 * @type {(markdown: string) => Counts}
 */
export function cardCounts(markdown) {
  const headline = markdown.match(/^\*\*[\d,]+ sentences in ([\d,]+) languages\b/m);
  if (!headline) throw new Error("the card has no headline with its language count");
  const extracts = markdown.match(/\bfrom the ([\d,]+) \[Geofabrik\]/);
  if (!extracts) throw new Error("the card does not name its number of Geofabrik extracts");
  return { languages: headline[1], regions: extracts[1] };
}
