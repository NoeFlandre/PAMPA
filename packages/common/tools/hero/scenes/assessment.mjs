// The scene of the dataset card's hero image: the whole eval in flat vector icons, bold labels only.
//
// Sentences and photo captions go to a predictor (an LLM, or nearest neighbours in
// embedding space); their predicted land classes are checked against the map at their
// place (EUNIS or WorldCover), and F1 with 95% intervals scores the match.
import { arrow, box, dot, ellipse, line, polygon, text, title } from "../engine.mjs";

/** @import { Icon } from "../engine.mjs" */

export const SIZE = { width: 1460, height: 570 };

// --- Icons: (x, y) is the top-left corner of each ----------------------------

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
const cameraIcon = (x, y) => [
  box(x + 32, y, 46, 22, "photo"),
  box(x, y + 16, 128, 90, "photo"),
  ellipse(x + 64, y + 61, 58, 58, "paper"),
  ellipse(x + 64, y + 61, 24, 24, "paper"),
];

/** @type {Icon} */
const llmIcon = (x, y) => [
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
const neighboursIcon = (x, y) => [
  ellipse(x + 75, y + 60, 140, 110, "paper", { dashed: true }),
  dot(x + 75, y + 60, 18),
  ...[
    [-38, -20],
    [30, -30],
    [40, 22],
    [-20, 34],
    [-50, 12],
  ].map(([dx, dy]) => ellipse(x + 75 + dx, y + 60 + dy, 20, 20, "predict", { solid: true })),
];

/** @type {Icon} */
const mapIcon = (x, y) => [
  polygon(
    [
      [x, y + 20],
      [x + 60, y],
      [x + 120, y + 20],
      [x + 180, y],
      [x + 180, y + 120],
      [x + 120, y + 140],
      [x + 60, y + 120],
      [x, y + 140],
    ],
    "truth",
  ),
  line(
    [
      [x + 60, y],
      [x + 60, y + 120],
    ],
    1.6,
  ),
  line(
    [
      [x + 120, y + 20],
      [x + 120, y + 140],
    ],
    1.6,
  ),
  polygon(
    [
      [x + 75, y + 52],
      [x + 105, y + 52],
      [x + 90, y + 92],
    ],
    "ink",
  ),
  ellipse(x + 90, y + 47, 36, 36, "paper"),
];

// Three bars with their confidence intervals.
/** @type {Icon} */
const scoreIcon = (x, y) => [
  line([
    [x, y + 140],
    [x + 170, y + 140],
  ]),
  ...[
    [10, 70],
    [65, 100],
    [120, 55],
  ].flatMap(([dx, height]) => {
    const [left, mid, right] = [x + dx + 10, x + dx + 20, x + dx + 30];
    const [low, high] = [y + 162 - height, y + 118 - height];
    return [
      box(x + dx, y + 140 - height, 40, height, "score"),
      line(
        [
          [mid, high],
          [mid, low],
        ],
        2,
      ),
      line(
        [
          [left, high],
          [right, high],
        ],
        2,
      ),
      line(
        [
          [left, low],
          [right, low],
        ],
        2,
      ),
    ];
  }),
];

/** The scene. */
export const scene = () => [
  // The texts.
  ...sentencesIcon(105, 40),
  title(153, 196, "sentences"),
  ...cameraIcon(89, 280),
  title(153, 425, "captions"),
  // Every text goes to both predictors.
  line([
    [262, 110],
    [320, 230],
    [262, 340],
  ]),
  dot(320, 230),
  arrow([
    [320, 230],
    [380, 130],
    [430, 110],
  ]),
  arrow([
    [320, 230],
    [380, 330],
    [430, 350],
  ]),
  ...llmIcon(450, 30),
  title(525, 190, "LLM"),
  ...neighboursIcon(450, 280),
  title(525, 435, "k-NN"),
  // Predicted classes against the map at the place.
  arrow([
    [620, 100],
    [800, 150],
    [900, 215],
  ]),
  arrow([
    [620, 350],
    [800, 300],
    [900, 250],
  ]),
  text(950, 245, "vs", 46, { bold: true }),
  ...mapIcon(860, 330),
  title(950, 510, "EUNIS · WorldCover"),
  arrow([
    [950, 325],
    [950, 275],
  ]),
  // The score.
  arrow([
    [1000, 232],
    [1170, 232],
  ]),
  ...scoreIcon(1210, 120),
  title(1295, 320, "F1 ± 95% CI"),
];
