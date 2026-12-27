// Corpus pipeline: OpenStreetMap polygon to labelled sentences. Width 454 pt. Uses the helpers of ../lib.js.
import { arrow, C, docIcon, el, FONT, millions, mkSvg, percent, text } from "../lib.js";
import NUMBERS from "../numbers.json" with { type: "json" };

/** @import { Point, Surface } from "../lib.js" */

const PW = 454;

// ---------- icons (each centred on cx, cy, ~s wide) ----------
/** @satisfies {Record<string, (S: Surface, cx: number, cy: number, r?: number) => void>} */
const ic = {
  www(S, cx, cy, r = 9) {
    S.add(S.draw.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: "solid" }));
    S.add(S.draw.ellipse(cx, cy, r, 2 * r, { stroke: C.accent, strokeWidth: 0.7 }));
    S.add(S.draw.line(cx - r, cy, cx + r, cy, { stroke: C.accent, strokeWidth: 0.7 }));
  },
  wiki(S, cx, cy, r = 9) {
    S.add(S.draw.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: "solid" }));
    S.add(
      el(
        "text",
        {
          x: cx,
          y: cy + r * 0.42,
          "text-anchor": "middle",
          "font-family": FONT,
          "font-weight": 600,
          "font-size": r * 1.2,
          fill: C.ink,
        },
        "W",
      ),
    );
  },
  tag(S, cx, cy, r = 9) {
    // OSM description tag
    const x = cx - r,
      y = cy - r * 0.7,
      w = 2 * r,
      h = 1.4 * r;
    S.add(
      S.draw.polygon(
        [
          [x + 5, y],
          [x + w, y],
          [x + w, y + h],
          [x + 5, y + h],
          [x, y + h / 2],
        ],
        { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: "solid" },
      ),
    );
    S.add(el("circle", { cx: x + 5, cy: y + h / 2, r: 1.3, fill: C.accent }));
    S.add(S.draw.line(x + 9, y + h / 2 - 2, x + w - 3, y + h / 2 - 2, { stroke: C.muted, strokeWidth: 0.8 }));
    S.add(S.draw.line(x + 9, y + h / 2 + 2, x + w - 6, y + h / 2 + 2, { stroke: C.muted, strokeWidth: 0.8 }));
  },
};

/** @type {(S: Surface, x: number, y: number, big: string, small: string) => void} */
function stat(S, x, y, big, small) {
  text(S, x, y, big, { size: 10, weight: 600, color: C.accent, anchor: "middle" });
  text(S, x, y + 9.5, small, { size: 6.8, color: C.muted, anchor: "middle" });
}

// Worked example: one polygon flows to labelled sentences. NUMBERS.corpus counts them in the release.
function pipeline() {
  const N = NUMBERS.corpus;
  const H = 132,
    S = mkSvg(PW, H),
    cy = 66;
  // 1. a single polygon on a tiny map
  S.add(S.draw.rectangle(6, cy - 30, 70, 60, { fill: C.panel, fillStyle: "solid", stroke: C.ink, strokeWidth: 0.9 }));
  /** @type {Point[]} */
  const pg = [
    [18, cy - 14],
    [46, cy - 22],
    [64, cy - 2],
    [50, cy + 20],
    [22, cy + 14],
  ];
  S.add(S.draw.polygon(pg, { fill: C.accent, fillStyle: "tint", stroke: C.accent, strokeWidth: 2 }));
  S.add(
    S.draw.curve(
      [
        [10, cy + 26],
        [36, cy + 22],
        [70, cy + 27],
      ],
      { stroke: C.muted, strokeWidth: 1 },
    ),
  );
  // 2. three sources fan out
  const sy = [cy - 34, cy, cy + 34],
    sx = 120;
  ic.www(S, sx, sy[0], 9);
  ic.wiki(S, sx, sy[1], 9);
  ic.tag(S, sx, sy[2], 9);
  for (const y of sy) arrow(S, 80, cy, sx - 14, y, { width: 0.8, color: C.muted });
  // 3. documents with language
  const dx = 150;
  ["fr", "ja", "sw"].forEach((l, i) => {
    const y = sy[i] - 10;
    arrow(S, sx + 12, sy[i], dx - 3, sy[i], { width: 0.8, color: C.muted });
    docIcon(S, dx, y, 30, 20, { lines: 2 });
    S.add(S.draw.rectangle(dx + 20, y - 5, 15, 10, { fill: C.accent, fillStyle: "solid", stroke: "none" }));
    text(S, dx + 27.5, y + 0.3, l, { size: 6.5, weight: 600, color: C.white, anchor: "middle" });
  });
  // 4. sentences with two relevance ticks, EN, and a vector for the relevant ones
  const tx = 212;
  for (const y of sy) arrow(S, 184, y, tx - 4, cy - 30 + (y - sy[0]) * 0.6 + 10, { width: 0.8, color: C.muted });
  const marks = [
    [1, 1],
    [1, 0],
    [0, 0],
    [1, 1],
    [0, 0],
    [1, 1],
  ];
  const c1 = tx + 110,
    c2 = tx + 136,
    ex = tx + 154,
    vx = ex + 18;
  marks.forEach((r, i) => {
    const y = cy - 33 + i * 11.5;
    const w = [92, 70, 84, 64, 80, 74][i];
    S.add(S.draw.rectangle(tx, y, w, 8, { stroke: C.ink, strokeWidth: 0.8, fill: C.white, fillStyle: "solid" }));
    S.add(S.draw.line(tx + 4, y + 4, tx + w - 6, y + 4, { stroke: C.muted, strokeWidth: 0.8 }));
    r.forEach((ok, k) => {
      const mx = k ? c2 : c1,
        my = y + 4;
      if (ok)
        S.add(
          el("path", {
            d: `M${mx - 2.6},${my} l2,2.2 l3.4,-4.6`,
            stroke: C.accent,
            "stroke-width": 1.4,
            fill: "none",
            "stroke-linecap": "round",
            "stroke-linejoin": "round",
          }),
        );
      else
        S.add(
          el("path", {
            d: `M${mx - 2},${my - 2} l4,4 M${mx + 2},${my - 2} l-4,4`,
            stroke: C.muted,
            "stroke-width": 1.1,
            fill: "none",
            "stroke-linecap": "round",
          }),
        );
    });
    S.add(S.draw.rectangle(ex, y, 13, 8, { stroke: C.ink, strokeWidth: 0.6, fill: C.panel, fillStyle: "solid" }));
    text(S, ex + 6.5, y + 4.3, "EN", { size: 5.2, weight: 600, anchor: "middle" });
    // only relevant sentences get a vector: LFM2.5 said yes (or failed and Gemma said yes, not drawn)
    if (r[0])
      for (let j = 0; j < 5; j++)
        S.add(
          el("rect", {
            x: vx + j * 5.2,
            y: y + 1.2,
            width: 4.2,
            height: 5.6,
            fill: [C.accent, C.light, C.panel, C.muted, C.accent][(i + j) % 5],
            stroke: C.ink,
            "stroke-width": 0.3,
          }),
        );
  });
  const hy = cy - 44;
  text(S, c1, hy, "LFM2.5", { size: 6.3, weight: 500, anchor: "middle", color: C.muted });
  text(S, c2, hy, "Gemma", { size: 6.3, weight: 500, anchor: "middle", color: C.muted });
  text(S, ex + 6.5, hy, "EN", { size: 6.3, weight: 500, anchor: "middle", color: C.muted });
  text(S, vx + 12.5, hy, "vector", { size: 6.3, weight: 500, anchor: "middle", color: C.muted });
  // stats
  const by = H - 16;
  stat(S, 41, by, millions(N.polygons, 2), "OSM polygons");
  stat(S, tx + 46, by, millions(N.sentences), "sentences");
  text(S, c1, by, percent(N.lfm_relevant / N.sentences, 1), {
    size: 8,
    weight: 600,
    color: C.accent,
    anchor: "middle",
  });
  text(S, c2, by, percent(N.gemma_relevant / N.sentences, 1), {
    size: 8,
    weight: 600,
    color: C.accent,
    anchor: "middle",
  });
  text(S, (c1 + c2) / 2, by + 9.5, "relevant", { size: 6.8, color: C.muted, anchor: "middle" });
  return S;
}

export const FIGURES = { figure: pipeline };
