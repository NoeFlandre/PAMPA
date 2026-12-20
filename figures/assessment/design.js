// How the assessment works, in four figures of the report: the nearest-neighbour vote, round-robin sampling over
// H3 cells, the held-out test regions and where neighbours come from, and the fair pairs of text groups. Width
// 454 pt. FINAL maps each file to its design. The other designs were tried along the way. Uses ../lib.js.
// The values drawn follow pampa_assessment: a class is true when it covers at least 10% of the polygon
// (GOLD_MIN_SHARE), round robin over H3 resolution-5 cells up to 100,000 texts, 20% of the resolution-2 cells
// held out (TEST_SHARE), a class predicted when half the neighbours carry it (VOTE_SHARE).
const W = 454;
const hexPts = (cx, cy, r) => [0, 1, 2, 3, 4, 5].map((i) => [cx + r * Math.cos(i * Math.PI / 3), cy + r * Math.sin(i * Math.PI / 3)]);
function hex(S, cx, cy, r, o = {}) { return S.add(S.rc.polygon(hexPts(cx, cy, r), { stroke: C.ink, strokeWidth: 0.9, roughness: 0.6, ...o })); }
const head = (S, x, y, s, o = {}) => text(S, x, y, s, { size: 7, weight: 500, anchor: 'middle', color: C.muted, ...o });
const title = (S, x, y, s, o = {}) => text(S, x, y, s, { size: 8.5, weight: 600, color: C.accent, ...o });
function dot(S, x, y, kind, r = 2.4) {
  if (kind === 'hollow') return S.add(el('circle', { cx: x, cy: y, r: r * 0.85, fill: C.white, stroke: C.muted, 'stroke-width': 0.7 }));
  const fill = { light: C.light, ink: C.ink, dark: C.accent }[kind] || C.accent;
  return S.add(el('circle', { cx: x, cy: y, r, fill, stroke: kind === 'light' ? C.accent : 'none', 'stroke-width': 0.5 }));
}
function cross(S, x, y, s = 3, col = C.accent) {
  S.add(el('path', { d: `M${x - s},${y - s} L${x + s},${y + s} M${x + s},${y - s} L${x - s},${y + s}`, stroke: col, 'stroke-width': 1.2, 'stroke-linecap': 'round' }));
}
function stat(S, x, y, big, small) {
  text(S, x, y, big, { size: 12, weight: 600, color: C.accent, anchor: 'middle' });
  if (small) text(S, x, y + 11, small, { size: 6.8, color: C.muted, anchor: 'middle' });
}
// seeded random
function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296); }
const SPOTS = [[-8, -8], [0, -8], [8, -8], [-8, 0], [0, 0], [8, 0], [-8, 8], [0, 8], [8, 8]];
const ORDER9 = [4, 0, 8, 2, 6, 1, 7, 3, 5];

// ---------- 1. round robin against a random draw ----------
// counts per cell, and which texts each row draws: kind per text index
const COUNTS = [2, 9, 1, 5, 3];
const RANDOM_PICKS = [[], [0, 2, 4, 7], [], [1, 3, 4], [2]];          // 8 texts, drawn at random
const RR_PICKS = [[[0, 'dark'], [1, 'light']], [[0, 'dark'], [1, 'light']], [[0, 'dark']], [[0, 'dark'], [1, 'light']], [[0, 'dark']]];
function cellRow(S, x0, y, step, r, picks, kindOf) {
  COUNTS.forEach((n, i) => {
    const cx = x0 + i * step;
    hex(S, cx, y, r, { fill: C.white, fillStyle: 'solid' });
    const got = new Map(picks[i].map((p) => (Array.isArray(p) ? p : [p, kindOf])));
    for (let j = 0; j < n; j++) {
      const [u, v] = SPOTS[ORDER9[j]];
      dot(S, cx + u * r / 24, y + v * r / 24, got.get(j) || 'hollow', 2.4 * r / 24);
    }
  });
}
function rrVsRandom(S, x0, y0, o = {}) {
  const r = o.r || 24, step = o.step || 62, gap = o.gap || 64, lx = o.lx ?? 8;
  const cx0 = x0 + (o.cx || 112);
  const y1 = y0 + r + 4, y2 = y1 + gap;
  text(S, lx, y1, 'random', { size: 8.5, weight: 600, color: C.ink });
  text(S, lx, y2, 'round robin', { size: 8.5, weight: 600, color: C.accent });
  cellRow(S, cx0, y1, step, r, RANDOM_PICKS, 'ink');
  cellRow(S, cx0, y2, step, r, RR_PICKS);
  if (o.stats !== false) {
    const sx = cx0 + 4 * step + r + 30;
    stat(S, sx, y1 - 3, '3 / 5', 'cells reached');
    stat(S, sx, y2 - 3, '5 / 5', 'cells reached');
  }
  return [y2 + r];
}
function rrLegend(S, x, y, items) {
  let cx = x;
  for (const [k, s] of items) {
    dot(S, cx, y, k);
    const t = text(S, cx + 6, y + 0.4, s, { size: 7, color: C.muted });
    cx += 14 + t.getBBox().width + 10;
  }
}

// ---------- 2. the round-robin order, as a staircase ----------
const SC = [3, 1, 5, 2, 4, 2];
const CELL_ORDER = [2, 0, 4, 1, 5, 3];   // seeded order of the cells inside a round
const CUT = 13;
function staircase(S, x0, y0) {
  const cw = 40, sq = 17, rowH = 21, cx0 = x0 + 104;
  // positions
  const pos = SC.map(() => []); let p = 0;
  for (let rd = 0; rd < 5; rd++) for (const c of CELL_ORDER) if (SC[c] > rd) pos[c][rd] = ++p;
  SC.forEach((n, c) => {
    const cx = cx0 + c * cw;
    hex(S, cx, y0 + 12, 11, { fill: C.panel, fillStyle: 'solid' });
    for (let rd = 0; rd < n; rd++) {
      const y = y0 + 32 + rd * rowH, k = pos[c][rd] <= CUT;
      S.add(S.rc.rectangle(cx - sq / 2, y, sq, sq, k ? { fill: C.panel, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.1, roughness: 0.6 }
        : { stroke: C.muted, strokeWidth: 0.7, roughness: 0.6 }));
      text(S, cx, y + sq / 2 + 0.5, String(pos[c][rd]), { size: 7.5, weight: 600, anchor: 'middle', color: k ? C.accent : C.muted });
    }
  });
  for (let rd = 0; rd < 5; rd++) text(S, cx0 - 30, y0 + 32 + rd * rowH + sq / 2, `round ${rd + 1}`, { size: 7.5, anchor: 'end', color: rd < 3 ? C.ink : C.muted, weight: 500 });
  text(S, cx0 - 30, y0 + 12, 'H3 res-5 cells', { size: 7, anchor: 'end', color: C.muted });
  // order arrow along round 1
  const xr = cx0 + 5 * cw + 22;
  arrow(S, cx0 - 12, y0 + 32 + 5 * rowH + 4, cx0 + 5 * cw + 10, y0 + 32 + 5 * rowH + 4, { color: C.muted, width: 0.8 });
  head(S, (cx0 + cx0 + 5 * cw) / 2, y0 + 32 + 5 * rowH + 14, 'read round by round, cells in a fixed random order');
  // right: the cut
  stat(S, xr + 52, y0 + 60, 'first 100k', 'of this order');
  S.add(S.rc.rectangle(xr + 26, y0 + 86, 12, 12, { fill: C.panel, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.1, roughness: 0.6 }));
  text(S, xr + 44, y0 + 92.5, 'sampled', { size: 7, color: C.ink });
  S.add(S.rc.rectangle(xr + 26, y0 + 104, 12, 12, { stroke: C.muted, strokeWidth: 0.7, roughness: 0.6 }));
  text(S, xr + 44, y0 + 110.5, 'left out', { size: 7, color: C.muted });
}

// ---------- 3. held-out regions and neighbours ----------
const GR = 19, COLS = 6, ROWS = 3;
const TEST = new Set(['2,1', '5,0', '0,2', '4,2']);
function grid(x0, y0) {
  const out = [];
  for (let c = 0; c < COLS; c++) for (let r = 0; r < ROWS; r++) {
    const x = x0 + GR + c * 1.5 * GR, y = y0 + GR * 0.87 + r * Math.sqrt(3) * GR + (c % 2 ? Math.sqrt(3) / 2 * GR : 0);
    out.push({ c, r, x, y, test: TEST.has(`${c},${r}`) });
  }
  return out;
}
function textsIn(cells, seed) {
  const R = rng(seed), pts = [];
  for (const h of cells) {
    const n = 3;
    for (let i = 0; i < n; i++) {
      const a = (i / n) * 2 * Math.PI + R() * 1.6, d = GR * (0.28 + 0.3 * R());
      pts.push({ x: h.x + d * Math.cos(a), y: h.y + d * Math.sin(a), test: h.test, h });
    }
  }
  return pts;
}
function splitMap(S, x0, y0, mode) {
  const cells = grid(x0, y0), pts = textsIn(cells, 11);
  for (const h of cells) hex(S, h.x, h.y, GR, h.test
    ? { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.8, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1.4 }
    : { stroke: C.muted, strokeWidth: 0.8 });
  const qh = cells.find((h) => h.c === 2 && h.r === 1);
  const q = { x: qh.x - 2, y: qh.y + 1 };
  const train = pts.filter((p) => !p.test);
  let nn;
  if (mode === 'location') nn = [...train].sort((a, b) => Math.hypot(a.x - q.x, a.y - q.y) - Math.hypot(b.x - q.x, b.y - q.y)).slice(0, 5);
  else { const R = rng(5); nn = [...train].filter((p) => Math.hypot(p.x - q.x, p.y - q.y) > 55).sort(() => R() - 0.5).slice(0, 5); }
  if (mode) for (const p of nn) S.add(S.rc.line(q.x, q.y, p.x, p.y, { stroke: C.accent, strokeWidth: 0.9, roughness: 0.5, disableMultiStroke: true }));
  for (const p of pts) {
    if (p.test) { if (!(Math.abs(p.x - q.x) < 6 && Math.abs(p.y - q.y) < 6)) S.add(el('circle', { cx: p.x, cy: p.y, r: 2.1, fill: C.white, stroke: C.ink, 'stroke-width': 0.8 })); }
    else dot(S, p.x, p.y, mode && nn.includes(p) ? 'dark' : 'light', mode && nn.includes(p) ? 2.6 : 2);
  }
  if (mode) {
    S.add(el('circle', { cx: q.x, cy: q.y, r: 4.2, fill: C.white, stroke: C.accent, 'stroke-width': 1.6 }));
    S.add(el('circle', { cx: q.x, cy: q.y, r: 1.5, fill: C.accent }));
  }
  return { w: GR * 2 + (COLS - 1) * 1.5 * GR, h: (ROWS + 0.5) * Math.sqrt(3) * GR, cells, q };
}
function splitLegend(S, x, y, o = {}) {
  S.add(S.rc.rectangle(x, y - 5, 12, 10, { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.6, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1.1, roughness: 0.5 }));
  let t = text(S, x + 16, y + 0.4, o.testLabel || 'test region', { size: 7, color: C.ink }); x += 16 + t.getBBox().width + 14;
  S.add(S.rc.rectangle(x, y - 5, 12, 10, { stroke: C.muted, strokeWidth: 0.8, roughness: 0.5 }));
  t = text(S, x + 16, y + 0.4, 'train region', { size: 7, color: C.ink }); x += 16 + t.getBBox().width + 14;
  S.add(el('circle', { cx: x + 3, cy: y, r: 2.1, fill: C.white, stroke: C.ink, 'stroke-width': 0.8 }));
  t = text(S, x + 9, y + 0.4, 'test text', { size: 7, color: C.ink }); x += 9 + t.getBBox().width + 14;
  dot(S, x + 3, y, 'light', 2);
  t = text(S, x + 9, y + 0.4, 'train text', { size: 7, color: C.ink }); x += 9 + t.getBBox().width + 14;
  if (o.nn !== false) { dot(S, x + 3, y, 'dark', 2.6); text(S, x + 9, y + 0.4, 'neighbour', { size: 7, color: C.ink }); }
}

// ---------- 4. the vote of k = 5 neighbours ----------
const NEIGH = [['tree', 'grass'], ['tree'], ['tree', 'built'], ['grass'], ['tree', 'grass']];
function vote(S, x0, y0) {
  // query
  docIcon(S, x0 + 4, y0 + 52, 36, 26, { lines: 3 });
  head(S, x0 + 22, y0 + 88, 'test text');
  // neighbours
  const nx = x0 + 92, rowH = 21;
  NEIGH.forEach((ks, i) => {
    const y = y0 + 12 + i * rowH;
    S.add(S.rc.line(x0 + 44, y0 + 65, nx - 4, y + 7, { stroke: C.muted, strokeWidth: 0.7, roughness: 0.5, disableMultiStroke: true }));
    docIcon(S, nx, y, 20, 14, { lines: 2 });
    ks.forEach((k, j) => swatch(S, k, nx + 26 + j * 13, y + 2, 10, 10));
  });
  head(S, nx + 26, y0 + 2, 'k = 5 nearest train texts');
  // tally
  const tx = x0 + 214, bw = 110, unit = bw / 5;
  const tally = [['tree', 4], ['grass', 3], ['built', 1]];
  tally.forEach(([k, v], i) => {
    const y = y0 + 26 + i * 24, on = v >= 2.5;
    swatch(S, k, tx - 16, y + 1, 10, 10);
    S.add(el('rect', { x: tx, y, width: v * unit, height: 12, fill: C.white }));
    S.add(S.rc.rectangle(tx, y, v * unit, 12, { ...CLS[k].o, stroke: on ? C.ink : C.muted, strokeWidth: 0.8, roughness: 0.6 }));
    text(S, tx + v * unit + 4, y + 6.5, `${v} / 5`, { size: 7.5, weight: 600, color: on ? C.ink : C.muted });
  });
  const hx = tx + 2.5 * unit;
  dashed(S, hx, y0 + 18, hx, y0 + 98, { color: C.accent, width: 1.2, dash: '3 2' });
  text(S, hx, y0 + 12, 'half', { size: 7.5, weight: 600, color: C.accent, anchor: 'middle' });
  arrow(S, nx + 60, y0 + 62, tx - 22, y0 + 62, { color: C.muted, width: 0.8 });
  // output
  const ox = x0 + 362;
  arrow(S, tx + bw + 8, y0 + 56, ox - 4, y0 + 56, { color: C.accent, width: 0.9 });
  chip(S, 'tree', ox, y0 + 38); chip(S, 'grass', ox, y0 + 58);
  head(S, ox + 36, y0 + 92, 'else: the most held class');
}

// group marks: group 1 a green disc, group 2 a dark square
function gmark(S, x, y, g, sz = 1) {
  if (g === 1) return S.add(el('circle', { cx: x, cy: y, r: 2.8 * sz, fill: C.accent }));
  const a = 2.6 * sz; return S.add(el('rect', { x: x - a, y: y - a, width: 2 * a, height: 2 * a, fill: C.white, stroke: C.ink, 'stroke-width': 1.1 }));
}
// ---------- 5. fair pairs: shared cells, then one class mix ----------
const MIX_A = [['built', 50], ['tree', 30], ['water', 20]];
const MIX_B = [['built', 70], ['tree', 10], ['crop', 20]];
const TARGET = { built: 75, tree: 25 };   // pooled over the class sets both groups hold
function bar(S, x, y, w, h, mix, o = {}) {
  let cx = x;
  for (const [k, s] of mix) {
    const L = w * s / 100, ghost = o.ghost && !(k in TARGET);
    S.add(el('rect', { x: cx, y, width: L, height: h, fill: C.white }));
    S.add(S.rc.rectangle(cx, y, L, h, ghost ? { stroke: C.muted, strokeWidth: 0.6, roughness: 0.6, strokeLineDash: [2, 2] } : { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7, roughness: 0.6 }));
    if (o.weights) {
      const wt = k in TARGET ? (TARGET[k] * (100 - mix.filter(([q]) => !(q in TARGET)).reduce((a, [, v]) => a + v, 0)) / 100 / s) : 0;
      text(S, cx + L / 2, y + h + 8, '×' + (wt === 0 ? '0' : wt.toFixed(1).replace(/\.0$/, '')), { size: 7, weight: 600, anchor: 'middle', color: wt === 0 ? C.muted : C.accent });
    }
    if (ghost) cross(S, cx + L / 2, y + h / 2, 3, C.muted);
    cx += L;
  }
}
function sharedCells(S, x0, y0) {
  const r = 18;
  const cells = [[x0 + 20, y0 + 20, [1, 2, 1], true], [x0 + 20, y0 + 54, [1, 1, 1], false], [x0 + 50, y0 + 37, [2, 1, 2], true]];
  for (const [x, y, gs, keep] of cells) {
    hex(S, x, y, r, keep ? { fill: C.panel, fillStyle: 'solid' } : { stroke: C.muted });
    gs.forEach((g, j) => gmark(S, x - 7 + j * 7, y + (j % 2 ? 3.5 : -3.5), g));
    if (!keep) cross(S, x, y, 10, C.muted);
  }
}
function fairPair(S, x0, y0) {
  // labels of the two groups
  gmark(S, x0 + 6, y0 + 100, 1); text(S, x0 + 13, y0 + 100.4, 'land use  or  English', { size: 7, color: C.ink });
  gmark(S, x0 + 6, y0 + 113, 2); text(S, x0 + 13, y0 + 113.4, 'other  or  translated', { size: 7, color: C.ink });
  head(S, x0 + 42, y0 + 2, 'keep cells holding both');
  sharedCells(S, x0 + 2, y0 + 12);
  arrow(S, x0 + 90, y0 + 48, x0 + 112, y0 + 48, { color: C.muted, width: 0.8 });
  // before
  const bx = x0 + 128, bw = 120, bh = 14;
  head(S, bx + bw / 2, y0 + 2, 'class mix per group');
  gmark(S, bx - 9, y0 + 32, 1, 1.2); bar(S, bx, y0 + 25, bw, bh, MIX_A, { weights: true });
  gmark(S, bx - 9, y0 + 70, 2, 1.2); bar(S, bx, y0 + 63, bw, bh, MIX_B, { weights: true });
  arrow(S, bx + bw + 10, y0 + 50, bx + bw + 40, y0 + 50, { color: C.accent, width: 0.9 });
  text(S, bx + bw + 25, y0 + 40, 'weight', { size: 7, weight: 600, color: C.accent, anchor: 'middle' });
  // after
  const ax = bx + bw + 52;
  head(S, ax + bw / 2, y0 + 2, 'same mix');
  const after = [['built', 75], ['tree', 25]];
  gmark(S, ax - 9, y0 + 32, 1, 1.2); bar(S, ax, y0 + 25, bw, bh, after);
  gmark(S, ax - 9, y0 + 70, 2, 1.2); bar(S, ax, y0 + 63, bw, bh, after);
  // legend of classes
  let lx = bx; for (const k of ['built', 'tree', 'water', 'crop']) { lx += chip(S, k, lx, y0 + 94, { size: 6.8, h: 13 }) + 5; }
  head(S, ax + bw / 2, y0 + 120, 'a class set held by one group only weighs 0');
}

const DESIGNS = {
  A_rr_vs_random() {
    const S = mkSvg(W, 172);
    head(S, 260, 8, '20 texts in 5 H3 res-5 cells, draw 8');
    const [yb] = rrVsRandom(S, 0, 18);
    rrLegend(S, 112, yb + 18, [['ink', 'drawn at random'], ['dark', 'round 1'], ['light', 'round 2'], ['hollow', 'not drawn']]);
    return S;
  },
  B_rr_staircase() {
    const S = mkSvg(W, 170);
    staircase(S, 0, 4);
    return S;
  },
  C_split_neighbours() {
    const S = mkSvg(W, 184), pw = 218;
    const a = splitMap(S, 6, 22, 'text');
    const b = splitMap(S, pw + 18, 22, 'location');
    title(S, 6 + a.w / 2, 10, 'kNN by text', { anchor: 'middle' });
    head(S, 6 + a.w / 2, 158, 'closest in meaning, from any train region', { color: C.ink });
    title(S, pw + 18 + b.w / 2, 10, 'kNN by location', { anchor: 'middle' });
    head(S, pw + 18 + b.w / 2, 158, 'closest on the map, outside the test regions', { color: C.ink });
    splitLegend(S, 40, 175, { testLabel: 'test region (20% of H3 res-2)' });
    return S;
  },
  D_split_only() {
    const S = mkSvg(W, 150);
    const a = splitMap(S, 10, 6, null);
    // right: what each side is used for
    const x = a.w + 40;
    S.add(S.rc.rectangle(x, 22, 14, 12, { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.6, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1.2, roughness: 0.5 }));
    title(S, x + 22, 28, '20% of H3 res-2 regions');
    text(S, x + 22, 41, 'their sampled texts are scored', { size: 7.5, color: C.ink });
    S.add(S.rc.rectangle(x, 66, 14, 12, { stroke: C.muted, strokeWidth: 0.9, roughness: 0.5 }));
    text(S, x + 22, 72, 'other regions', { size: 8.5, weight: 600, color: C.ink });
    text(S, x + 22, 85, 'their sampled texts are the only', { size: 7.5, color: C.ink });
    text(S, x + 22, 96, 'neighbours kNN can use', { size: 7.5, color: C.ink });
    head(S, x + 22, 124, 'a test text never sees a neighbour', { anchor: 'start' });
    head(S, x + 22, 134, 'from its own region', { anchor: 'start' });
    return S;
  },
  E_knn_vote() {
    const S = mkSvg(W, 124);
    vote(S, 2, 8);
    return S;
  },
  F_fair_pairs() {
    const S = mkSvg(W, 132);
    fairPair(S, 4, 6);
    return S;
  },
  G_one_figure() {
    // (a) round robin vs random, (b) held-out regions and text neighbours
    const S = mkSvg(W, 160);
    text(S, 4, 9, '(a) sampling, until 100k texts', { size: 8.5, weight: 600, color: C.ink });
    const r = 15, step = 36;
    const cx0 = 22;
    const y1 = 46, y2 = 104;
    text(S, cx0 - 15, y1 - 22, 'random', { size: 7.5, weight: 600, color: C.ink });
    text(S, cx0 - 15, y2 - 22, 'round robin', { size: 7.5, weight: 600, color: C.accent });
    cellRow(S, cx0, y1, step, r, RANDOM_PICKS, 'ink');
    cellRow(S, cx0, y2, step, r, RR_PICKS);
    text(S, cx0 + 4 * step + 2, y1 - 22, '3 / 5 cells', { size: 7.5, weight: 600, color: C.muted, anchor: 'end' });
    text(S, cx0 + 4 * step + 2, y2 - 22, '5 / 5 cells', { size: 7.5, weight: 600, color: C.accent, anchor: 'end' });
    rrLegend(S, cx0 - 8, 136, [['ink', 'drawn at random'], ['dark', 'round 1']]);
    rrLegend(S, cx0 - 8, 149, [['light', 'round 2'], ['hollow', 'not drawn']]);
    // (b)
    const bx = 196;
    text(S, bx, 9, '(b) held-out regions', { size: 8.5, weight: 600, color: C.ink });
    const a = splitMap(S, bx + 2, 20, 'text');
    splitLegendSmall(S, bx + 4, 148);
    return S;
  },
};
function splitLegendSmall(S, x, y) {
  S.add(S.rc.rectangle(x, y - 5, 12, 10, { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.6, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1.1, roughness: 0.5 }));
  let t = text(S, x + 16, y + 0.4, 'test 20%', { size: 7, color: C.ink }); x += 16 + t.getBBox().width + 10;
  S.add(S.rc.rectangle(x, y - 5, 12, 10, { stroke: C.muted, strokeWidth: 0.8, roughness: 0.5 }));
  t = text(S, x + 16, y + 0.4, 'train', { size: 7, color: C.ink }); x += 16 + t.getBBox().width + 10;
  dot(S, x + 3, y, 'dark', 2.6); text(S, x + 9, y + 0.4, 'k nearest by text', { size: 7, color: C.ink });
}
const FINAL = {
  assessment_knn_vote: 'E_knn_vote',
  assessment_round_robin: 'B_rr_staircase',
  assessment_heldout_knn: 'C_split_neighbours',
  assessment_fair_pairs: 'F_fair_pairs',
};
