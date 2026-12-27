// Geotagged photos pipeline: platforms to captions and embeddings. Width 454 pt. Uses the helpers of ../lib.js.
import { arrow, C, docIcon, el, FONT, grouped, millions, mkSvg, text } from "../lib.js";
import NUMBERS from "../numbers.json" with { type: "json" };

/** @import { Look, Surface } from "../lib.js" */

const PW = 454;

// ---------- icons (centred on cx, cy) ----------
const pi = {
  /** @type {(S: Surface, cx: number, cy: number, r: number) => void} */
  ring(S, cx, cy, r) {
    S.add(S.draw.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: "solid" }));
  },
  // photo sharing: a small camera
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  camera(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    const w = r * 1.1,
      h = r * 0.75;
    S.add(
      el("rect", {
        x: cx - w / 2,
        y: cy - h / 2 + 0.6,
        width: w,
        height: h,
        rx: 1,
        fill: "none",
        stroke: C.ink,
        "stroke-width": 0.8,
      }),
    );
    S.add(el("rect", { x: cx - w * 0.18, y: cy - h / 2 - 0.8, width: w * 0.36, height: 1.4, fill: C.ink }));
    S.add(el("circle", { cx, cy: cy + 0.6, r: h * 0.28, fill: C.accent }));
  },
  // street-level: a road vanishing to the horizon
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  road(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    S.add(
      el("path", {
        d: `M${cx - r * 0.6},${cy + r * 0.55} L${cx - 0.6},${cy - r * 0.35} M${cx + r * 0.6},${cy + r * 0.55} L${cx + 0.6},${cy - r * 0.35}`,
        stroke: C.ink,
        "stroke-width": 0.8,
        fill: "none",
        "stroke-linecap": "round",
      }),
    );
    S.add(
      el("path", {
        d: `M${cx},${cy + r * 0.5} L${cx},${cy + r * 0.25} M${cx},${cy + r * 0.05} L${cx},${cy - r * 0.12}`,
        stroke: C.accent,
        "stroke-width": 0.9,
        "stroke-linecap": "round",
      }),
    );
    S.add(
      el("line", {
        x1: cx - r * 0.75,
        y1: cy - r * 0.35,
        x2: cx + r * 0.75,
        y2: cy - r * 0.35,
        stroke: C.muted,
        "stroke-width": 0.6,
      }),
    );
  },
  // media archive: W
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  wiki(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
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
  // citizen science: a leaf
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  leaf(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    const a = r * 0.55;
    S.add(
      el("path", {
        d: `M${cx - a},${cy + a} C${cx - a},${cy - a * 0.4} ${cx - a * 0.2},${cy - a} ${cx + a},${cy - a} C${cx + a},${cy + a * 0.2} ${cx + a * 0.3},${cy + a} ${cx - a},${cy + a} Z`,
        fill: C.accent,
        stroke: "none",
        opacity: 0.85,
      }),
    );
    S.add(
      el("path", {
        d: `M${cx - a},${cy + a} L${cx + a * 0.55},${cy - a * 0.55}`,
        stroke: C.white,
        "stroke-width": 0.6,
      }),
    );
  },
  // camera trap: a box strapped to a trunk
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  trap(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    S.add(
      el("line", {
        x1: cx - r * 0.45,
        y1: cy - r * 0.8,
        x2: cx - r * 0.45,
        y2: cy + r * 0.8,
        stroke: C.muted,
        "stroke-width": 1.6,
      }),
    );
    S.add(
      el("rect", {
        x: cx - r * 0.3,
        y: cy - r * 0.4,
        width: r * 0.8,
        height: r * 0.8,
        rx: 0.8,
        fill: C.white,
        stroke: C.ink,
        "stroke-width": 0.8,
      }),
    );
    S.add(el("circle", { cx: cx + r * 0.1, cy, r: r * 0.17, fill: C.accent }));
  },
  /** @type {(S: Surface, cx: number, ys: number[], r?: number) => void} */
  platforms(S, cx, ys, r = 7) {
    [pi.camera, pi.road, pi.wiki, pi.leaf, pi.trap].forEach((icon, i) => {
      icon(S, cx, ys[i], r);
    });
  },
  // H3 cells, one crowded and capped (kept dots in accent, dropped ones hollow)
  /** @type {(S: Surface, cx: number, cy: number, r?: number) => void} */
  hexes(S, cx, cy, r = 11) {
    /** @type {(x: number, y: number, o: Look) => void} */
    const hex = (x, y, o) =>
      S.add(
        S.draw.polygon(
          [0, 1, 2, 3, 4, 5].map((i) => [x + r * Math.cos((i * Math.PI) / 3), y + r * Math.sin((i * Math.PI) / 3)]),
          { stroke: C.ink, strokeWidth: 0.8, ...o },
        ),
      );
    const dx = 1.5 * r,
      dy = (Math.sqrt(3) / 2) * r;
    const cells = [
      [cx - dx, cy - dy],
      [cx - dx, cy + dy],
      [cx, cy],
      [cx + dx, cy - dy],
      [cx + dx, cy + dy],
      [cx, cy - 2 * dy],
      [cx, cy + 2 * dy],
    ];
    cells.forEach(([x, y], i) => {
      hex(x, y, i === 2 ? { fill: C.panel, fillStyle: "solid", stroke: C.accent, strokeWidth: 1.4 } : {});
    });
    // scattered photos in quiet cells
    const few = [
      [-dx - 3, -dy - 2],
      [-dx + 3, -dy + 3],
      [-dx + 1, dy + 1],
      [dx - 2, -dy + 1],
      [dx + 3, dy - 2],
      [dx - 3, dy + 3],
      [2, -2 * dy + 1],
      [-3, 2 * dy - 1],
      [3, 2 * dy + 2],
    ];
    for (const [u, v] of few) S.add(el("circle", { cx: cx + u, cy: cy + v, r: 1.1, fill: C.accent }));
    // crowded cell: some kept, some over the cap
    let k = 0;
    for (let j = -2; j <= 2; j++)
      for (let i = -2; i <= 2; i++) {
        const x = cx + i * 3.4 + (j % 2 ? 1.7 : 0),
          y = cy + j * 3.1;
        if (Math.hypot(x - cx, y - cy) > r * 0.78) continue;
        const kept = k++ % 3 !== 2;
        S.add(
          el(
            "circle",
            kept
              ? { cx: x, cy: y, r: 1.1, fill: C.accent }
              : { cx: x, cy: y, r: 1.0, fill: C.white, stroke: C.muted, "stroke-width": 0.5 },
          ),
        );
      }
  },
  // one photo: frame, hills, sun
  /** @type {(S: Surface, cx: number, cy: number, w?: number, h?: number) => void} */
  photo(S, cx, cy, w = 38, h = 30) {
    const x = cx - w / 2,
      y = cy - h / 2;
    S.add(S.draw.rectangle(x, y, w, h, { fill: C.white, fillStyle: "solid", stroke: C.ink, strokeWidth: 1 }));
    S.add(
      S.draw.polygon(
        [
          [x + 3, y + h - 3],
          [x + w * 0.35, y + h * 0.42],
          [x + w * 0.55, y + h * 0.65],
          [x + w * 0.72, y + h * 0.5],
          [x + w - 3, y + h - 3],
        ],
        { fill: C.accent, fillStyle: "tint", stroke: C.accent, strokeWidth: 1 },
      ),
    );
    S.add(el("circle", { cx: x + w * 0.76, cy: y + h * 0.27, r: 2.6, fill: C.light }));
  },
  // a caption: document with a model chip
  /** @type {(S: Surface, x: number, y: number, name: string, o?: { w?: number, h?: number, cw?: number }) => void} */
  caption(S, x, y, name, o = {}) {
    const w = o.w || 34,
      h = o.h || 20;
    docIcon(S, x, y, w, h, { lines: 2 });
    const cw = o.cw || 24;
    S.add(S.draw.rectangle(x + w - cw + 6, y - 5, cw, 10, { fill: C.accent, fillStyle: "solid", stroke: "none" }));
    text(S, x + w - cw / 2 + 6, y + 0.3, name, { size: 6, weight: 600, color: C.white, anchor: "middle" });
  },
  /** @type {(S: Surface, x: number, y: number, seed?: number, n?: number, k?: number) => void} */
  vector(S, x, y, seed = 0, n = 5, k = 1) {
    for (let j = 0; j < n; j++)
      S.add(
        el("rect", {
          x: x + j * 5.2 * k,
          y,
          width: 4.2 * k,
          height: 5.6 * k,
          fill: [C.accent, C.light, C.panel, C.muted, C.accent][(seed + j) % 5],
          stroke: C.ink,
          "stroke-width": 0.3,
        }),
      );
  },
  // image embedding (SigLIP2) + landscape score gauge
  /** @type {(S: Surface, x: number, y: number, w?: number, v?: number) => void} */
  score(S, x, y, w = 26, v = 0.72) {
    S.add(S.draw.rectangle(x, y, w, 6, { stroke: C.ink, strokeWidth: 0.7, fill: C.white, fillStyle: "solid" }));
    S.add(el("rect", { x: x + 0.8, y: y + 0.8, width: (w - 1.6) * v, height: 4.4, fill: C.light }));
  },
};

/** @type {(S: Surface, x: number, y: number, big: string, small: string) => void} */
function stat(S, x, y, big, small) {
  text(S, x, y, big, { size: 10, weight: 600, color: C.accent, anchor: "middle" });
  text(S, x, y + 9.5, small, { size: 6.8, color: C.muted, anchor: "middle" });
}

// Worked example with the image branch, ending at the embeddings.
function pipeline() {
  const H = 132,
    S = mkSvg(PW, H),
    cy = 58,
    hy = 10,
    M = { width: 0.8, color: C.muted };
  // 1. eight platforms (five kinds)
  const px = 20,
    ys = [cy - 38, cy - 19, cy, cy + 19, cy + 38];
  pi.platforms(S, px, ys, 7.6);
  // 2. density cap on H3 cells
  const hx = 106;
  for (const y of ys) arrow(S, px + 11, y, hx - 29, cy + (y - cy) * 0.35, M);
  pi.hexes(S, hx, cy, 11.5);
  text(S, hx, hy, `${grouped(NUMBERS.settings.photos_per_cell)} per platform per cell`, {
    size: 6.5,
    weight: 500,
    anchor: "middle",
    color: C.muted,
  });
  // 3. a stored photo
  const phx = 224;
  arrow(S, hx + 25, cy, phx - 27, cy, M);
  pi.photo(S, phx, cy, 44, 34);
  // 4. image branch: SigLIP2 embedding + landscape score
  const cx0 = 304,
    sy = cy - 40;
  arrow(S, phx + 4, cy - 18, cx0 - 4, sy + 3.5, { ...M, curve: [phx + 10, sy + 3.5] });
  pi.vector(S, cx0, sy, 3, 6, 1.15);
  pi.score(S, cx0 + 40, sy + 0.2, 30, 0.72);
  text(S, cx0 + 76, sy + 3.6, "SigLIP2 · landscape", { size: 6.5, weight: 500, color: C.muted });
  // 5. two captions, each embedded by Harrier
  const cys = [cy - 8, cy + 28],
    vx = cx0 + 72;
  for (const y of cys) arrow(S, phx + 24, cy + (y - cy) * 0.2, cx0 - 4, y + 11, M);
  pi.caption(S, cx0, cys[0], "Gemma", { w: 40, h: 22, cw: 27 });
  pi.caption(S, cx0, cys[1], "LFM", { w: 40, h: 22, cw: 20 });
  cys.forEach((y, i) => {
    arrow(S, cx0 + 50, y + 11, vx - 4, y + 11, M);
    pi.vector(S, vx, y + 7.8, i * 2, 6, 1.15);
  });
  text(S, vx + 46, (cys[0] + cys[1]) / 2 + 11, "Harrier", { size: 6.5, weight: 500, color: C.muted });
  S.add(
    el("path", {
      d: `M${vx + 43},${cys[0] + 11} q4,0 4,8 v${(cys[1] - cys[0]) / 2 - 16} M${vx + 43},${cys[1] + 11} q4,0 4,-8 v${-((cys[1] - cys[0]) / 2 - 16)}`,
      stroke: C.muted,
      "stroke-width": 0.7,
      fill: "none",
    }),
  );
  // stats
  const by = H - 16;
  stat(S, px + 4, by, String(NUMBERS.photos.platforms), "platforms");
  stat(S, phx, by, millions(NUMBERS.photos.photos), "photos");
  return S;
}

export const FIGURES = { figure: pipeline };
