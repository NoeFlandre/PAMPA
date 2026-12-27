// How the assessment works, in four figures of the report: the nearest-neighbour vote, round-robin sampling over
// H3 cells, the held-out test regions and where neighbours come from, and the fair pairs of text groups. Width
// 454 pt. Uses ../lib.js. NUMBERS.settings holds what pampa_assessment applies: the size of the sample, the H3
// resolutions, the share of regions held out and the share of the neighbours a class needs. The texts, classes
// and cells drawn are examples.
import { arrow, C, CLS, chip, dashed, docIcon, el, mkSvg, percent, swatch, text, thousands } from "../lib.js";
import NUMBERS from "../numbers.json" with { type: "json" };

/** @import { ClassName, Look, Point, Surface, Words } from "../lib.js" */
/** @typedef {{ x: number, y: number }} Spot */
/** @typedef {Spot & { c: number, r: number, test: boolean }} Cell a cell of the map, by its column and row */
/** @typedef {Spot & { test: boolean }} Place a text on the map, in a test or a train cell */
/** @typedef {[ClassName, number][]} Mix how much of each class */

const W = 454;
/** @type {(cx: number, cy: number, r: number) => Point[]} */
const hexPts = (cx, cy, r) =>
  [0, 1, 2, 3, 4, 5].map((i) => [cx + r * Math.cos((i * Math.PI) / 3), cy + r * Math.sin((i * Math.PI) / 3)]);
/** @type {(S: Surface, cx: number, cy: number, r: number, o?: Look) => SVGElement} */
function hex(S, cx, cy, r, o = {}) {
  return S.add(S.draw.polygon(hexPts(cx, cy, r), { stroke: C.ink, strokeWidth: 0.9, ...o }));
}
/** @type {(S: Surface, x: number, y: number, s: string, o?: Words) => void} */
const head = (S, x, y, s, o = {}) => text(S, x, y, s, { size: 7, weight: 500, anchor: "middle", color: C.muted, ...o });
/** @type {(S: Surface, x: number, y: number, s: string, o?: Words) => void} */
const title = (S, x, y, s, o = {}) => text(S, x, y, s, { size: 8.5, weight: 600, color: C.accent, ...o });
/** @type {(S: Surface, x: number, y: number, kind: "light" | "dark", r: number) => SVGElement} */
function dot(S, x, y, kind, r) {
  const [fill, stroke] = kind === "light" ? [C.light, C.accent] : [C.accent, "none"];
  return S.add(el("circle", { cx: x, cy: y, r, fill, stroke, "stroke-width": 0.5 }));
}
/** @type {(S: Surface, x: number, y: number, s: number, col: string) => void} */
function cross(S, x, y, s, col) {
  S.add(
    el("path", {
      d: `M${x - s},${y - s} L${x + s},${y + s} M${x + s},${y - s} L${x - s},${y + s}`,
      stroke: col,
      "stroke-width": 1.2,
      "stroke-linecap": "round",
    }),
  );
}
/** @type {(S: Surface, x: number, y: number, big: string, small: string) => void} */
function stat(S, x, y, big, small) {
  text(S, x, y, big, { size: 12, weight: 600, color: C.accent, anchor: "middle" });
  if (small) text(S, x, y + 11, small, { size: 6.8, color: C.muted, anchor: "middle" });
}
// seeded random
/** @type {(seed: number) => () => number} */
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s * 1664525 + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

// ---------- 2. the round-robin order, as a staircase ----------
const SC = [3, 1, 5, 2, 4, 2];
const CELL_ORDER = [2, 0, 4, 1, 5, 3]; // seeded order of the cells inside a round
const CUT = 13;
/** @type {(S: Surface, x0: number, y0: number) => void} */
function staircase(S, x0, y0) {
  const cw = 40,
    sq = 17,
    rowH = 21,
    cx0 = x0 + 104;
  // positions
  /** @type {number[][]} */
  const pos = SC.map(() => []);
  let p = 0;
  for (let rd = 0; rd < 5; rd++) for (const c of CELL_ORDER) if (SC[c] > rd) pos[c][rd] = ++p;
  SC.forEach((n, c) => {
    const cx = cx0 + c * cw;
    hex(S, cx, y0 + 12, 11, { fill: C.panel, fillStyle: "solid" });
    for (let rd = 0; rd < n; rd++) {
      const y = y0 + 32 + rd * rowH,
        k = pos[c][rd] <= CUT;
      S.add(
        S.draw.rectangle(
          cx - sq / 2,
          y,
          sq,
          sq,
          k
            ? { fill: C.panel, fillStyle: "solid", stroke: C.accent, strokeWidth: 1.1 }
            : { stroke: C.muted, strokeWidth: 0.7 },
        ),
      );
      text(S, cx, y + sq / 2 + 0.5, String(pos[c][rd]), {
        size: 7.5,
        weight: 600,
        anchor: "middle",
        color: k ? C.accent : C.muted,
      });
    }
  });
  for (let rd = 0; rd < 5; rd++)
    text(S, cx0 - 30, y0 + 32 + rd * rowH + sq / 2, `round ${rd + 1}`, {
      size: 7.5,
      anchor: "end",
      color: rd < 3 ? C.ink : C.muted,
      weight: 500,
    });
  text(S, cx0 - 30, y0 + 12, `H3 res-${NUMBERS.settings.sampling_resolution} cells`, {
    size: 7,
    anchor: "end",
    color: C.muted,
  });
  // order arrow along round 1
  const xr = cx0 + 5 * cw + 22;
  arrow(S, cx0 - 12, y0 + 32 + 5 * rowH + 4, cx0 + 5 * cw + 10, y0 + 32 + 5 * rowH + 4, { color: C.muted, width: 0.8 });
  head(S, (cx0 + cx0 + 5 * cw) / 2, y0 + 32 + 5 * rowH + 14, "read round by round, cells in a fixed random order");
  // right: the cut
  stat(S, xr + 52, y0 + 60, `first ${thousands(NUMBERS.settings.sampled_texts)}`, "of this order");
  S.add(
    S.draw.rectangle(xr + 26, y0 + 86, 12, 12, {
      fill: C.panel,
      fillStyle: "solid",
      stroke: C.accent,
      strokeWidth: 1.1,
    }),
  );
  text(S, xr + 44, y0 + 92.5, "sampled", { size: 7, color: C.ink });
  S.add(S.draw.rectangle(xr + 26, y0 + 104, 12, 12, { stroke: C.muted, strokeWidth: 0.7 }));
  text(S, xr + 44, y0 + 110.5, "left out", { size: 7, color: C.muted });
}

// ---------- 3. held-out regions and neighbours ----------
const GR = 19,
  COLS = 6,
  ROWS = 3;
const TEST = new Set(["2,1", "5,0", "0,2", "4,2"]);
/** @type {(x0: number, y0: number) => Cell[]} */
function grid(x0, y0) {
  const out = [];
  for (let c = 0; c < COLS; c++)
    for (let r = 0; r < ROWS; r++) {
      const x = x0 + GR + c * 1.5 * GR,
        y = y0 + GR * 0.87 + r * Math.sqrt(3) * GR + (c % 2 ? (Math.sqrt(3) / 2) * GR : 0);
      out.push({ c, r, x, y, test: TEST.has(`${c},${r}`) });
    }
  return out;
}
/** @type {(cells: Cell[], seed: number) => Place[]} */
function textsIn(cells, seed) {
  const R = rng(seed),
    pts = [];
  for (const h of cells) {
    const n = 3;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * 2 * Math.PI + R() * 1.6,
        d = GR * (0.28 + 0.3 * R());
      pts.push({ x: h.x + d * Math.cos(a), y: h.y + d * Math.sin(a), test: h.test });
    }
  }
  return pts;
}
/** @type {(p: Spot, q: Spot) => number} */
const distance = (p, q) => Math.hypot(p.x - q.x, p.y - q.y);
// The five texts closest to q on the map.
/** @type {(texts: Place[], q: Spot) => Place[]} */
const closest = (texts, q) => [...texts].sort((a, b) => distance(a, q) - distance(b, q)).slice(0, 5);
// Five texts from anywhere but around q, in a fixed random order.
/** @type {(texts: Place[], q: Spot) => Place[]} */
function farAway(texts, q) {
  const R = rng(5);
  return texts
    .filter((p) => distance(p, q) > 55)
    .sort(() => R() - 0.5)
    .slice(0, 5);
}
// A text on the map: a train text, darker when it is a neighbour, or a test text, unless the test text q covers it.
/** @type {(S: Surface, p: Place, q: Spot, neighbour: boolean) => void} */
function mapText(S, p, q, neighbour) {
  if (!p.test) dot(S, p.x, p.y, neighbour ? "dark" : "light", neighbour ? 2.6 : 2);
  else if (Math.abs(p.x - q.x) >= 6 || Math.abs(p.y - q.y) >= 6)
    S.add(el("circle", { cx: p.x, cy: p.y, r: 2.1, fill: C.white, stroke: C.ink, "stroke-width": 0.8 }));
}
/** @type {(S: Surface, x0: number, y0: number, mode: "text" | "location") => number} */
function splitMap(S, x0, y0, mode) {
  const map = grid(x0, y0),
    pts = textsIn(map, 11);
  for (const h of map)
    hex(
      S,
      h.x,
      h.y,
      GR,
      h.test
        ? { fill: C.accent, fillStyle: "tint", stroke: C.accent, strokeWidth: 1.4 }
        : { stroke: C.muted, strokeWidth: 0.8 },
    );
  const q = { x: x0 + 4 * GR - 2, y: y0 + GR * 0.87 + Math.sqrt(3) * GR + 1 }; // a test text of the cell 2,1
  const train = pts.filter((p) => !p.test);
  const nn = mode === "location" ? closest(train, q) : farAway(train, q);
  for (const p of nn) S.add(S.draw.line(q.x, q.y, p.x, p.y, { stroke: C.accent, strokeWidth: 0.9 }));
  for (const p of pts) mapText(S, p, q, nn.includes(p));
  S.add(el("circle", { cx: q.x, cy: q.y, r: 4.2, fill: C.white, stroke: C.accent, "stroke-width": 1.6 }));
  S.add(el("circle", { cx: q.x, cy: q.y, r: 1.5, fill: C.accent }));
  return GR * 2 + (COLS - 1) * 1.5 * GR; // its width
}
/** @type {(S: Surface, x0: number, y: number, testLabel: string) => void} */
function splitLegend(S, x0, y, testLabel) {
  let x = x0;
  // One entry: its mark, drawn at x, then its words.
  /** @type {(words: string, width: number, mark: (at: number) => void) => void} */
  const entry = (words, width, mark) => {
    mark(x);
    x += width + text(S, x + width, y + 0.4, words, { size: 7, color: C.ink }).getBBox().width + 14;
  };
  /** @type {Look} */
  const region = { fill: C.accent, fillStyle: "tint", stroke: C.accent, strokeWidth: 1.1 };
  entry(testLabel, 16, (at) => S.add(S.draw.rectangle(at, y - 5, 12, 10, region)));
  entry("train region", 16, (at) => S.add(S.draw.rectangle(at, y - 5, 12, 10, { stroke: C.muted, strokeWidth: 0.8 })));
  entry("test text", 9, (at) =>
    S.add(el("circle", { cx: at + 3, cy: y, r: 2.1, fill: C.white, stroke: C.ink, "stroke-width": 0.8 })),
  );
  entry("train text", 9, (at) => dot(S, at + 3, y, "light", 2));
  entry("neighbour", 9, (at) => dot(S, at + 3, y, "dark", 2.6));
}

// ---------- 4. the vote of k = 5 neighbours ----------
/** @type {ClassName[][]} */
const NEIGH = [["tree", "grass"], ["tree"], ["tree", "built"], ["grass"], ["tree", "grass"]];
/** @type {(S: Surface, x0: number, y0: number) => void} */
function vote(S, x0, y0) {
  // query
  docIcon(S, x0 + 4, y0 + 52, 36, 26, { lines: 3 });
  head(S, x0 + 22, y0 + 88, "test text");
  // neighbours
  const nx = x0 + 92,
    rowH = 21;
  NEIGH.forEach((ks, i) => {
    const y = y0 + 12 + i * rowH;
    S.add(S.draw.line(x0 + 44, y0 + 65, nx - 4, y + 7, { stroke: C.muted, strokeWidth: 0.7 }));
    docIcon(S, nx, y, 20, 14, { lines: 2 });
    ks.forEach((k, j) => {
      swatch(S, k, nx + 26 + j * 13, y + 2, 10, 10);
    });
  });
  head(S, nx + 26, y0 + 2, "k = 5 nearest train texts");
  // tally
  const tx = x0 + 214,
    bw = 110,
    unit = bw / 5,
    needed = 5 * NUMBERS.settings.vote_share;
  /** @type {Mix} */
  const tally = [
    ["tree", 4],
    ["grass", 3],
    ["built", 1],
  ];
  tally.forEach(([k, v], i) => {
    const y = y0 + 26 + i * 24,
      on = v >= needed;
    swatch(S, k, tx - 16, y + 1, 10, 10);
    S.add(el("rect", { x: tx, y, width: v * unit, height: 12, fill: C.white }));
    S.add(S.draw.rectangle(tx, y, v * unit, 12, { ...CLS[k].o, stroke: on ? C.ink : C.muted, strokeWidth: 0.8 }));
    text(S, tx + v * unit + 4, y + 6.5, `${v} / 5`, { size: 7.5, weight: 600, color: on ? C.ink : C.muted });
  });
  const hx = tx + needed * unit;
  dashed(S, hx, y0 + 18, hx, y0 + 98, { color: C.accent, width: 1.2, dash: "3 2" });
  text(S, hx, y0 + 12, NUMBERS.settings.vote_share === 0.5 ? "half" : percent(NUMBERS.settings.vote_share), {
    size: 7.5,
    weight: 600,
    color: C.accent,
    anchor: "middle",
  });
  arrow(S, nx + 60, y0 + 62, tx - 22, y0 + 62, { color: C.muted, width: 0.8 });
  // output
  const ox = x0 + 362;
  arrow(S, tx + bw + 8, y0 + 56, ox - 4, y0 + 56, { color: C.accent, width: 0.9 });
  chip(S, "tree", ox, y0 + 38);
  chip(S, "grass", ox, y0 + 58);
  head(S, ox + 36, y0 + 92, "else: the most held class");
}

// group marks: group 1 a green disc, group 2 a dark square
/** @type {(S: Surface, x: number, y: number, g: number, sz?: number) => SVGElement} */
function gmark(S, x, y, g, sz = 1) {
  if (g === 1) return S.add(el("circle", { cx: x, cy: y, r: 2.8 * sz, fill: C.accent }));
  const a = 2.6 * sz;
  return S.add(
    el("rect", { x: x - a, y: y - a, width: 2 * a, height: 2 * a, fill: C.white, stroke: C.ink, "stroke-width": 1.1 }),
  );
}
// ---------- 5. fair pairs: shared cells, then one class mix ----------
/** @type {Mix} */
const MIX_A = [
  ["built", 50],
  ["tree", 30],
  ["water", 20],
];
/** @type {Mix} */
const MIX_B = [
  ["built", 70],
  ["tree", 10],
  ["crop", 20],
];
/** @type {Partial<Record<ClassName, number>>} */
const TARGET = { built: 75, tree: 25 }; // pooled over the class sets both groups hold
/** @type {(S: Surface, x: number, y: number, w: number, h: number, mix: Mix, o?: { weights?: boolean }) => void} */
function bar(S, x, y, w, h, mix, o = {}) {
  let cx = x;
  for (const [k, s] of mix) {
    const L = (w * s) / 100;
    S.add(el("rect", { x: cx, y, width: L, height: h, fill: C.white }));
    S.add(S.draw.rectangle(cx, y, L, h, { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7 }));
    if (o.weights) {
      const target = TARGET[k];
      const wt =
        target !== undefined
          ? (target * (100 - mix.filter(([q]) => !(q in TARGET)).reduce((a, [, v]) => a + v, 0))) / 100 / s
          : 0;
      text(S, cx + L / 2, y + h + 8, `×${wt === 0 ? "0" : wt.toFixed(1).replace(/\.0$/, "")}`, {
        size: 7,
        weight: 600,
        anchor: "middle",
        color: wt === 0 ? C.muted : C.accent,
      });
    }
    cx += L;
  }
}
/** @type {(S: Surface, x0: number, y0: number) => void} */
function sharedCells(S, x0, y0) {
  const r = 18;
  /** @type {[number, number, number[], boolean][]} */
  const cells = [
    [x0 + 20, y0 + 20, [1, 2, 1], true],
    [x0 + 20, y0 + 54, [1, 1, 1], false],
    [x0 + 50, y0 + 37, [2, 1, 2], true],
  ];
  for (const [x, y, gs, keep] of cells) {
    hex(S, x, y, r, keep ? { fill: C.panel, fillStyle: "solid" } : { stroke: C.muted });
    gs.forEach((g, j) => {
      gmark(S, x - 7 + j * 7, y + (j % 2 ? 3.5 : -3.5), g);
    });
    if (!keep) cross(S, x, y, 10, C.muted);
  }
}
/** @type {(S: Surface, x0: number, y0: number) => void} */
function fairPair(S, x0, y0) {
  // labels of the two groups
  gmark(S, x0 + 6, y0 + 100, 1);
  text(S, x0 + 13, y0 + 100.4, "land use  or  English", { size: 7, color: C.ink });
  gmark(S, x0 + 6, y0 + 113, 2);
  text(S, x0 + 13, y0 + 113.4, "other  or  translated", { size: 7, color: C.ink });
  head(S, x0 + 42, y0 + 2, "keep cells holding both");
  sharedCells(S, x0 + 2, y0 + 12);
  arrow(S, x0 + 90, y0 + 48, x0 + 112, y0 + 48, { color: C.muted, width: 0.8 });
  // before
  const bx = x0 + 128,
    bw = 120,
    bh = 14;
  head(S, bx + bw / 2, y0 + 2, "class mix per group");
  gmark(S, bx - 9, y0 + 32, 1, 1.2);
  bar(S, bx, y0 + 25, bw, bh, MIX_A, { weights: true });
  gmark(S, bx - 9, y0 + 70, 2, 1.2);
  bar(S, bx, y0 + 63, bw, bh, MIX_B, { weights: true });
  arrow(S, bx + bw + 10, y0 + 50, bx + bw + 40, y0 + 50, { color: C.accent, width: 0.9 });
  text(S, bx + bw + 25, y0 + 40, "weight", { size: 7, weight: 600, color: C.accent, anchor: "middle" });
  // after
  const ax = bx + bw + 52;
  head(S, ax + bw / 2, y0 + 2, "same mix");
  /** @type {Mix} */
  const after = [
    ["built", 75],
    ["tree", 25],
  ];
  gmark(S, ax - 9, y0 + 32, 1, 1.2);
  bar(S, ax, y0 + 25, bw, bh, after);
  gmark(S, ax - 9, y0 + 70, 2, 1.2);
  bar(S, ax, y0 + 63, bw, bh, after);
  // legend of classes
  let lx = bx;
  /** @type {ClassName[]} */
  const drawn = ["built", "tree", "water", "crop"];
  for (const k of drawn) {
    lx += chip(S, k, lx, y0 + 94, { size: 6.8, h: 13 }) + 5;
  }
  head(S, ax + bw / 2, y0 + 120, "a class set held by one group only weighs 0");
}

function knnVote() {
  const S = mkSvg(W, 124);
  vote(S, 2, 8);
  return S;
}

function roundRobin() {
  const S = mkSvg(W, 170);
  staircase(S, 0, 4);
  return S;
}

function heldOut() {
  const S = mkSvg(W, 184),
    pw = 218;
  const a = splitMap(S, 6, 22, "text");
  const b = splitMap(S, pw + 18, 22, "location");
  title(S, 6 + a / 2, 10, "kNN by text", { anchor: "middle" });
  head(S, 6 + a / 2, 158, "closest in meaning, from any train region", { color: C.ink });
  title(S, pw + 18 + b / 2, 10, "kNN by location", { anchor: "middle" });
  head(S, pw + 18 + b / 2, 158, "closest on the map, outside the test regions", { color: C.ink });
  const { test_share, split_resolution } = NUMBERS.settings;
  splitLegend(S, 40, 175, `test region (${percent(test_share)} of H3 res-${split_resolution})`);
  return S;
}

function fairPairs() {
  const S = mkSvg(W, 132);
  fairPair(S, 4, 6);
  return S;
}

export const FIGURES = {
  assessment_knn_vote: knnVote,
  assessment_round_robin: roundRobin,
  assessment_heldout_knn: heldOut,
  assessment_fair_pairs: fairPairs,
};
