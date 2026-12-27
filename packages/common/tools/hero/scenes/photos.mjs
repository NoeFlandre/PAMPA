// The scene of the dataset card's hero image: the whole pipeline in flat vector icons.
//
// Photo links from eight platforms become stored photos (deduplicated, capped per H3
// cell); SigLIP2 embeds and scores each photo, Gemma and LFM3-VL caption it, Harrier
// embeds the captions, and every table lands on the Hub, joined on the photo.
import { arrow, box, caption, dot, ellipse, line, polygon, title } from "../engine.mjs";

/** @import { Icon } from "../engine.mjs" */

export const SIZE = { width: 1460, height: 420 };

// --- Icons: (x, y) is the top-left corner of each ----------------------------

/** @type {Icon} */
const globeIcon = (x, y) => [
  ellipse(x + 70, y + 70, 130, 130, "text"),
  ellipse(x + 70, y + 70, 60, 130),
  line([
    [x + 8, y + 70],
    [x + 132, y + 70],
  ]),
  polygon(
    [
      [x + 98, y + 34],
      [x + 126, y + 34],
      [x + 112, y + 72],
    ],
    "ink",
  ),
  ellipse(x + 112, y + 30, 34, 34, "paper"),
];

/** @type {Icon} */
const photosIcon = (x, y) => [
  box(x + 30, y, 130, 100, "paper"),
  box(x + 15, y + 14, 130, 100, "paper"),
  box(x, y + 28, 130, 100, "photo"),
  box(x + 12, y + 40, 106, 76, "paper"),
  polygon(
    [
      [x + 16, y + 112],
      [x + 50, y + 70],
      [x + 72, y + 94],
      [x + 88, y + 80],
      [x + 114, y + 112],
    ],
    "photo",
  ),
  ellipse(x + 96, y + 58, 18, 18, "score", { solid: true }),
];

/** @type {Icon} */
const eyeIcon = (x, y) => [
  polygon(
    [
      [x, y + 50],
      [x + 40, y + 16],
      [x + 110, y + 16],
      [x + 150, y + 50],
      [x + 110, y + 84],
      [x + 40, y + 84],
    ],
    "predict",
  ),
  ellipse(x + 75, y + 50, 56, 56, "paper"),
  dot(x + 75, y + 50, 22),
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

/** The scene. */
export const scene = () => [
  // Where the photos come from, and the photos kept.
  ...globeIcon(60, 140),
  title(130, 320, "photo links"),
  caption(130, 348, "8 platforms"),
  arrow([
    [220, 210],
    [300, 210],
  ]),
  ...photosIcon(330, 145),
  title(410, 320, "stored photos"),
  caption(410, 348, "deduplicated · capped"),
  // Every stored photo goes to the image model and the two captioners; the captions are embedded.
  line([
    [500, 210],
    [550, 210],
  ]),
  dot(550, 210),
  arrow([
    [550, 210],
    [590, 90],
    [640, 70],
  ]),
  arrow([
    [550, 210],
    [640, 210],
  ]),
  arrow([
    [550, 210],
    [590, 330],
    [640, 350],
  ]),
  ...eyeIcon(660, 20),
  title(950, 66, "SigLIP2"),
  caption(950, 94, "embedding · landscape score"),
  ...bubbleIcon(660, 150),
  title(950, 206, "Gemma · LFM3-VL"),
  caption(950, 234, "two captions"),
  ...vectorIcon(650, 300),
  title(950, 346, "Harrier"),
  caption(950, 374, "caption embeddings"),
  // Everything lands in one dataset.
  arrow([
    [1110, 75],
    [1170, 120],
    [1205, 170],
  ]),
  arrow([
    [1140, 215],
    [1200, 215],
  ]),
  arrow([
    [1110, 355],
    [1170, 310],
    [1205, 260],
  ]),
  ...hubIcon(1230, 135),
  title(1305, 330, "on the Hub"),
  caption(1305, 358, "joined on the photo"),
];
