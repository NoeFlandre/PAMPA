// The scene of the iNaturalist Landscape Filtering card's hero image, in flat vector icons.
//
// iNaturalist photos of all taxa are capped per H3 cell, SigLIP2 scores each one for
// landscape content, and the photos at or above a threshold land on the Hub with the rest.
import { arrow, box, caption, dot, ellipse, line, polygon, title } from "../engine.mjs";

/** @import { Fill, Icon, Item, Point } from "../engine.mjs" */

export const SIZE = { width: 1460, height: 300 };

// --- Icons: (x, y) is the top-left corner of each ----------------------------

/** A photo of a leaf: what iNaturalist observers mostly shoot. */
/** @type {Icon} */
const leafPhotoIcon = (x, y) => [
  box(x + 24, y, 130, 100, "paper"),
  box(x, y + 20, 130, 100, "photo"),
  box(x + 12, y + 32, 106, 76, "paper"),
  polygon(
    [
      [x + 30, y + 98],
      [x + 40, y + 60],
      [x + 70, y + 42],
      [x + 100, y + 46],
      [x + 92, y + 78],
      [x + 60, y + 98],
    ],
    "truth",
  ),
  line([
    [x + 30, y + 98],
    [x + 92, y + 52],
  ]),
];

/** A flat-topped hexagon of radius r centred at (cx, cy). */
/** @type {(cx: number, cy: number, r: number, fill: Fill) => Item} */
const hexagon = (cx, cy, r, fill) =>
  polygon(
    [0, 1, 2, 3, 4, 5].map((k) => [cx + r * Math.cos((Math.PI / 3) * k), cy + r * Math.sin((Math.PI / 3) * k)]),
    fill,
  );

/** Three H3 cells, each holding a few photos. */
/** @type {Icon} */
const cellsIcon = (x, y) => {
  const r = 38;
  const h = r * Math.sqrt(3);
  /** @type {Point[]} */
  const centres = [
    [x + 45, y + 40],
    [x + 45 + 1.5 * r, y + 40 + h / 2],
    [x + 45, y + 40 + h],
  ];
  return [
    ...centres.map(([cx, cy], k) => hexagon(cx, cy, r, k === 1 ? "text" : "paper")),
    ...centres.flatMap(([cx, cy]) => [dot(cx - 10, cy - 6, 9), dot(cx + 10, cy + 2, 9), dot(cx - 2, cy + 14, 9)]),
  ];
};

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

/** A score histogram cut by a threshold: the bars right of it are kept. */
/** @type {Icon} */
const thresholdIcon = (x, y) => [
  line([
    [x, y + 120],
    [x + 160, y + 120],
  ]),
  ...[30, 70, 100, 80, 52, 34, 22, 14].map((h, k) =>
    box(x + 6 + k * 19, y + 120 - h, 15, h, k >= 5 ? "score" : "paper", { solid: k >= 5 }),
  ),
  line(
    [
      [x + 100, y + 4],
      [x + 100, y + 124],
    ],
    3,
  ),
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
  ...leafPhotoIcon(50, 40),
  title(130, 225, "iNaturalist"),
  caption(130, 253, "73M photos"),
  arrow([
    [215, 110],
    [290, 110],
  ]),
  ...cellsIcon(320, 45),
  title(410, 225, "H3 cells"),
  caption(410, 253, "≤ 1,000 per cell"),
  arrow([
    [495, 110],
    [575, 110],
  ]),
  ...eyeIcon(600, 60),
  title(675, 225, "SigLIP2"),
  caption(675, 253, "landscape score"),
  arrow([
    [770, 110],
    [850, 110],
  ]),
  ...thresholdIcon(870, 45),
  title(950, 225, "score ≥ t"),
  caption(950, 253, "2.2M at 0.04"),
  arrow([
    [1050, 110],
    [1140, 110],
  ]),
  ...hubIcon(1180, 40),
  title(1255, 225, "on the Hub"),
  caption(1255, 253, "all · subsets · embeddings"),
];
