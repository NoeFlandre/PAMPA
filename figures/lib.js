// Shared helpers of the diagrams (clean vector style): palette, shapes, text, icons, arrows.
export const C = {
  accent: "#4E7A2C",
  ink: "#1F2A30",
  panel: "#EAF5E2",
  muted: "#7A8490",
  light: "#98CC71",
  white: "#FFFFFF",
};
/** @typedef {[number, number]} Point */
/** @typedef {[number, number, number, number]} Box left, top, width, height */
/** @typedef {Record<string, string | number | undefined>} Attributes */
/** @typedef {{ stroke?: string, strokeWidth?: number, fill?: string, fillStyle?: "solid" | "tint" }} Look */
/** @typedef {{ size?: number, weight?: number, color?: string, anchor?: "start" | "middle" | "end", italic?: boolean }} Words */
/**
 * @typedef {{
 *   rectangle: (x: number, y: number, width: number, height: number, o?: Look) => SVGElement,
 *   polygon: (p: Point[], o?: Look) => SVGElement,
 *   line: (x1: number, y1: number, x2: number, y2: number, o?: Look) => SVGElement,
 *   path: (d: string, o?: Look) => SVGElement,
 *   circle: (cx: number, cy: number, dia: number, o?: Look) => SVGElement,
 *   ellipse: (cx: number, cy: number, w: number, h: number, o?: Look) => SVGElement,
 *   curve: (p: Point[], o?: Look) => SVGElement,
 * }} Shapes
 */
/** @typedef {keyof typeof CLS} ClassName */
/** @typedef {ReturnType<typeof mkSvg>} Surface a drawing: what makes its shapes, and what adds them to it */
/** @typedef {{ poly: (poly: Point[]) => Point[], cell: (u: number, v: number) => Box }} LandMap places on a map, given in 0 to 1 */
const NS = "http://www.w3.org/2000/svg";
export const FONT = "Fira Sans";
// Strokes are drawn this much thinner than the widths the designs give, for thin, precise lines.
const STROKE = 0.7;
// A 'tint' fill is the fill colour mixed with this much white.
const TINT = 0.6;

// Example land-cover classes (WorldCover-like names, generic enough for EUNIS too), each a flat colour.
/** @satisfies {Record<string, { name: string, o: Look }>} */
export const CLS = {
  tree: { name: "Tree cover", o: { fill: "#6E9A4C", fillStyle: "solid" } },
  grass: { name: "Grassland", o: { fill: "#CFE7BC", fillStyle: "solid" } },
  crop: { name: "Cropland", o: { fill: "#CDD2D6", fillStyle: "solid" } },
  built: { name: "Built-up", o: { fill: "#56616B", fillStyle: "solid" } },
  water: { name: "Water", o: { fill: "#9CC3CF", fillStyle: "solid" } },
};

// Map regions in normalised coords; later = on top. Background is grassland.
/** @type {[ClassName, Point[]][]} */
const REGIONS = [
  [
    "tree",
    [
      [0, 0],
      [0.47, 0],
      [0.53, 0.22],
      [0.42, 0.5],
      [0.33, 0.72],
      [0, 0.8],
    ],
  ],
  [
    "crop",
    [
      [0.7, 0],
      [1, 0],
      [1, 1],
      [0.64, 1],
      [0.71, 0.62],
      [0.66, 0.3],
    ],
  ],
  [
    "water",
    [
      [0, 0.86],
      [0.22, 0.8],
      [0.44, 0.9],
      [0.55, 1],
      [0, 1],
    ],
  ],
  [
    "built",
    [
      [0.46, 0.58],
      [0.58, 0.56],
      [0.6, 0.74],
      [0.47, 0.76],
    ],
  ],
];
// OSM polygon the sentence is tied to.
/** @type {Point[]} */
export const OSM = [
  [0.16, 0.22],
  [0.44, 0.1],
  [0.6, 0.32],
  [0.56, 0.66],
  [0.38, 0.76],
  [0.2, 0.56],
];
// Photo location.
/** @type {Point} */
export const PHOTO = [0.85, 0.83];

/** @type {(p: Point, poly: Point[]) => boolean} */
function pip(p, poly) {
  let inside = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i],
      [xj, yj] = poly[j];
    if (yi > p[1] !== yj > p[1] && p[0] < ((xj - xi) * (p[1] - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
/** @type {(p: Point) => ClassName} */
export function classAt(p) {
  /** @type {ClassName} */
  let c = "grass";
  for (const [k, poly] of REGIONS) if (pip(p, poly)) c = k;
  return c;
}
// Real shares of each class inside the OSM polygon (sampled).
/** @type {() => [ClassName, number][]} */
export function shares() {
  /** @type {Map<ClassName, number>} */
  const n = new Map();
  let tot = 0;
  for (let i = 0; i < 600; i++)
    for (let j = 0; j < 600; j++) {
      /** @type {Point} */
      const p = [(i + 0.5) / 600, (j + 0.5) / 600];
      if (!pip(p, OSM)) continue;
      const c = classAt(p);
      n.set(c, (n.get(c) ?? 0) + 1);
      tot++;
    }
  /** @type {(count: number) => number} */
  const share = (count) => Math.round((100 * count) / tot);
  return [...n].sort((a, b) => share(b[1]) - share(a[1])).map(([k, count]) => [k, share(count)]);
}

// Numbers as the figures write them: 99887086 is 99.9M, 0.318 is 31.8%, 100000 is 100k, 1000 is 1,000.
/** @type {(n: number, digits?: number) => string} */
export const millions = (n, digits = 1) => `${(n / 1e6).toFixed(digits)}M`;
/** @type {(n: number) => string} */
export const thousands = (n) => `${n / 1e3}k`;
/** @type {(share: number, digits?: number) => string} */
export const percent = (share, digits = 0) => `${(100 * share).toFixed(digits)}%`;
/** @type {(n: number) => string} */
export const grouped = (n) => n.toLocaleString("en-US");

/**
 * An empty drawing of w x h pt, in the page.
 * @param {number} w
 * @param {number} h
 */
export function mkSvg(w, h) {
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("xmlns", NS);
  svg.setAttribute("width", `${w}pt`);
  svg.setAttribute("height", `${h}pt`);
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  document.body.appendChild(svg);
  return {
    svg,
    draw: shapes(),
    /** @type {<T extends SVGElement>(n: T) => T} */
    add: (n) => {
      svg.appendChild(n);
      return n;
    },
  };
}
/** @type {<K extends keyof SVGElementTagNameMap>(tag: K, attrs: Attributes, content?: string) => SVGElementTagNameMap[K]} */
export function el(tag, attrs, content) {
  const e = document.createElementNS(NS, tag);
  for (const [k, value] of Object.entries(attrs)) if (value !== undefined) e.setAttribute(k, String(value));
  if (content !== undefined) e.textContent = content;
  return e;
}

// Fill colour mixed with white: (1 - k) of the colour.
/** @type {(col: string, k?: number) => string} */
function tint(col, k = TINT) {
  const c = [1, 3, 5].map((i) => parseInt(col.slice(i, i + 2), 16));
  return (
    "#" +
    c
      .map((v) =>
        Math.round(v + (255 - v) * k)
          .toString(16)
          .padStart(2, "0"),
      )
      .join("")
  );
}
// Shape options: stroke (default ink, 'none' for no outline), strokeWidth (default 0.9), and
// fill with fillStyle 'solid' (default) or 'tint' (a light shade of the fill).
/** @type {(o: Look, closed?: boolean) => Attributes} */
function paint(o, closed = true) {
  return {
    stroke: o.stroke ?? C.ink,
    "stroke-width": +((o.strokeWidth ?? 0.9) * STROKE).toFixed(3),
    "stroke-linejoin": "round",
    "stroke-linecap": "round",
    fill: closed && o.fill && o.fill !== "none" ? (o.fillStyle === "tint" ? tint(o.fill) : o.fill) : "none",
  };
}
// Catmull-Rom spline through the points, as cubic Beziers.
/** @type {(p: Point[]) => string} */
function spline(p) {
  let d = `M${p[0][0]},${p[0][1]}`;
  for (let i = 0; i < p.length - 1; i++) {
    const p0 = p[i - 1] || p[i],
      p1 = p[i],
      p2 = p[i + 1],
      p3 = p[i + 2] || p2;
    d += ` C${p1[0] + (p2[0] - p0[0]) / 6},${p1[1] + (p2[1] - p0[1]) / 6} ${p2[0] - (p3[0] - p1[0]) / 6},${p2[1] - (p3[1] - p1[1]) / 6} ${p2[0]},${p2[1]}`;
  }
  return d;
}
// The basic shapes, as SVG elements (sizes in pt, circle and ellipse by diameter).
/** @type {() => Shapes} */
function shapes() {
  /** @type {(p: Point[]) => string} */
  const pts = (p) => p.map((q) => q.join(",")).join(" ");
  return {
    rectangle: (x, y, width, height, o = {}) => el("rect", { x, y, width, height, ...paint(o) }),
    polygon: (p, o = {}) => el("polygon", { points: pts(p), ...paint(o) }),
    line: (x1, y1, x2, y2, o = {}) => el("line", { x1, y1, x2, y2, ...paint(o, false) }),
    path: (d, o = {}) => el("path", { d, ...paint(o) }),
    circle: (cx, cy, dia, o = {}) => el("circle", { cx, cy, r: dia / 2, ...paint(o) }),
    ellipse: (cx, cy, w, h, o = {}) => el("ellipse", { cx, cy, rx: w / 2, ry: h / 2, ...paint(o) }),
    curve: (p, o = {}) => el("path", { d: spline(p), ...paint(o, false) }),
  };
}
// The web font subset lacks ≥ and →, so draw them as strokes.
/** @type {(S: Surface, x: number, y: number, s: string, o?: Words) => SVGTextElement | SVGGElement} */
export function text(S, x, y, s, o = {}) {
  if (!/[≥→]/.test(s)) return text1(S, x, y, s, o);
  const sz = o.size || 8,
    parts = s
      .split(/([≥→])/)
      .map((t) => t.trim())
      .filter((t) => t !== ""),
    gap = sz * 0.28;
  /** @type {Record<string, number>} */
  const symW = { "≥": sz * 0.62 + 2 * gap, "→": sz * 1.05 + 2 * gap };
  const widths = parts.map(
    (t) =>
      symW[t] ??
      (() => {
        const n = text1(S, 0, 0, t, { ...o, anchor: "start" });
        const w = n.getComputedTextLength();
        n.remove();
        return w;
      })(),
  );
  const tot = widths.reduce((a, b) => a + b, 0);
  let cx = o.anchor === "middle" ? x - tot / 2 : o.anchor === "end" ? x - tot : x;
  const col = o.color || C.ink,
    sw = sz * ((o.weight ?? 400) >= 600 ? 0.1 : 0.085);
  const g = S.add(el("g", {}));
  parts.forEach((t, i) => {
    const w = widths[i];
    if (t === "≥") {
      const a = cx + gap + sz * 0.1,
        b = cx + gap + sz * 0.52,
        h = sz * 0.24,
        yc = y - sz * 0.1;
      g.appendChild(
        el("path", {
          d: `M${a},${yc - h} L${b},${yc} L${a},${yc + h} M${a},${yc + h + sz * 0.22} L${b},${yc + h + sz * 0.22}`,
          stroke: col,
          "stroke-width": sw,
          fill: "none",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        }),
      );
    } else if (t === "→") {
      const a = cx + gap + sz * 0.1,
        b = cx + w - gap - sz * 0.1,
        yc = y,
        h = sz * 0.22;
      g.appendChild(
        el("path", {
          d: `M${a},${yc} L${b},${yc} M${b - h * 1.2},${yc - h} L${b},${yc} L${b - h * 1.2},${yc + h}`,
          stroke: col,
          "stroke-width": sw,
          fill: "none",
          "stroke-linecap": "round",
          "stroke-linejoin": "round",
        }),
      );
    } else {
      const n = text1(S, cx, y, t, { ...o, anchor: "start" });
      g.appendChild(n);
    }
    cx += w;
  });
  return g;
}
/** @type {(S: Surface, x: number, y: number, s: string, o?: Words) => SVGTextElement} */
export function text1(S, x, y, s, o = {}) {
  return S.add(
    el(
      "text",
      {
        x,
        y,
        "font-family": FONT,
        "font-size": o.size || 8,
        "font-weight": o.weight || 400,
        fill: o.color || C.ink,
        "text-anchor": o.anchor || "start",
        "dominant-baseline": "middle",
        ...(o.italic ? { "font-style": "italic" } : {}),
      },
      s,
    ),
  );
}
/** @type {(poly: Point[], x: number, y: number, w: number, h: number) => Point[]} */
const scale = (poly, x, y, w, h) => poly.map(([u, v]) => [x + u * w, y + v * h]);

// Land-cover map. Returns helpers to place things in map coords.
/** @type {(S: Surface, x: number, y: number, w: number, h: number, o?: { opacity?: number, grid?: number, veil?: number }) => LandMap} */
export function landMap(S, x, y, w, h, o = {}) {
  const g = S.add(el("g", {}));
  const clip = `clip${document.querySelectorAll("clipPath").length + 1}`; // the same at every render
  const defs = S.add(el("defs", {}));
  const cp = el("clipPath", { id: clip });
  cp.appendChild(el("rect", { x, y, width: w, height: h }));
  defs.appendChild(cp);
  const inner = el("g", { "clip-path": `url(#${clip})`, opacity: o.opacity ?? 0.55 });
  g.appendChild(inner);
  const pad = 6;
  inner.appendChild(S.draw.rectangle(x - pad, y - pad, w + 2 * pad, h + 2 * pad, { ...CLS.grass.o, stroke: "none" }));
  for (const [k, poly] of REGIONS) {
    const pts = scale(
      poly.map(([u, v]) => [u < 0.001 ? -0.05 : u > 0.999 ? 1.05 : u, v < 0.001 ? -0.05 : v > 0.999 ? 1.05 : v]),
      x,
      y,
      w,
      h,
    );
    inner.appendChild(el("polygon", { points: pts.map((p) => p.join(",")).join(" "), fill: C.white }));
    inner.appendChild(S.draw.polygon(pts, { ...CLS[k].o, stroke: C.muted, strokeWidth: 0.5 }));
  }
  // one cell, the whole map, unless a grid is asked for
  const n = o.grid ?? 1,
    cw = w / n,
    rows = Math.round(h / cw),
    ch = h / rows;
  for (let i = 1; i < n; i++)
    inner.appendChild(
      el("line", {
        x1: x + i * cw,
        y1: y,
        x2: x + i * cw,
        y2: y + h,
        stroke: C.white,
        "stroke-width": 0.6,
        opacity: 0.9,
      }),
    );
  for (let j = 1; j < rows; j++)
    inner.appendChild(
      el("line", {
        x1: x,
        y1: y + j * ch,
        x2: x + w,
        y2: y + j * ch,
        stroke: C.white,
        "stroke-width": 0.6,
        opacity: 0.9,
      }),
    );
  if (o.veil) {
    const pp = scale(OSM, x, y, w, h);
    g.appendChild(
      el("path", {
        d: `M${x},${y}h${w}v${h}h${-w}Z M${pp.map((p) => p.join(",")).join(" L")}Z`,
        "fill-rule": "evenodd",
        fill: C.white,
        opacity: o.veil,
        "clip-path": `url(#${clip})`,
      }),
    );
  }
  g.appendChild(S.draw.rectangle(x, y, w, h, { stroke: C.ink, strokeWidth: 1 }));
  return {
    poly: (poly) => scale(poly, x, y, w, h),
    cell: (u, v) => [x + Math.floor(u * n) * cw, y + Math.floor(v * rows) * ch, cw, ch],
  };
}
/** @type {(S: Surface, m: LandMap) => void} */
export function osmOutline(S, m) {
  const pts = m.poly(OSM);
  S.add(el("polygon", { points: pts.map((p) => p.join(",")).join(" "), fill: C.white, opacity: 0 }));
  S.add(S.draw.polygon(pts, { stroke: C.accent, strokeWidth: 2.2 }));
}
/** @type {(S: Surface, x: number, y: number, s?: number) => void} */
export function pin(S, x, y, s = 1) {
  // teardrop tip at (x, y)
  const r = 4.2 * s;
  const d = `M ${x} ${y} C ${x - 1.5 * s} ${y - 4 * s}, ${x - r} ${y - 6 * s}, ${x - r} ${y - 9 * s} A ${r} ${r} 0 1 1 ${x + r} ${y - 9 * s} C ${x + r} ${y - 6 * s}, ${x + 1.5 * s} ${y - 4 * s}, ${x} ${y} Z`;
  S.add(S.draw.path(d, { fill: C.accent, fillStyle: "solid", stroke: C.ink, strokeWidth: 0.8 }));
  S.add(el("circle", { cx: x, cy: y - 9 * s, r: 1.5 * s, fill: C.white }));
}
/** @type {(S: Surface, cell: Box) => void} */
export function pixelBox(S, cell) {
  const [x, y, w, h] = cell;
  S.add(S.draw.rectangle(x, y, w, h, { stroke: C.accent, strokeWidth: 2 }));
}
/** @type {(S: Surface, x: number, y: number, w?: number, h?: number, o?: { lines?: number }) => void} */
export function docIcon(S, x, y, w = 34, h = 26, o = {}) {
  S.add(S.draw.rectangle(x, y, w, h, { fill: C.white, fillStyle: "solid", stroke: C.ink, strokeWidth: 1 }));
  const n = o.lines || 3;
  for (let i = 0; i < n; i++) {
    const ly = y + ((i + 1) * h) / (n + 1),
      lw = i === n - 1 ? w * 0.45 : w - 10;
    S.add(S.draw.line(x + 5, ly, x + 5 + lw, ly, { stroke: C.muted, strokeWidth: 1.1 }));
  }
}
/** @type {(S: Surface, x: number, y: number, w?: number, h?: number) => void} */
export function cameraIcon(S, x, y, w = 34, h = 24) {
  S.add(
    S.draw.rectangle(x + w * 0.32, y - 4, w * 0.3, 5, {
      fill: C.white,
      fillStyle: "solid",
      stroke: C.ink,
      strokeWidth: 0.9,
    }),
  );
  S.add(S.draw.rectangle(x, y, w, h, { fill: C.white, fillStyle: "solid", stroke: C.ink, strokeWidth: 1 }));
  S.add(
    S.draw.circle(x + w / 2, y + h / 2 + 1, h * 0.62, {
      stroke: C.ink,
      strokeWidth: 1,
      fill: C.panel,
      fillStyle: "solid",
    }),
  );
  S.add(el("circle", { cx: x + w / 2, cy: y + h / 2 + 1, r: h * 0.14, fill: C.accent }));
}
/** @type {(S: Surface, x1: number, y1: number, x2: number, y2: number, o?: { color?: string, width?: number, curve?: Point }) => void} */
export function arrow(S, x1, y1, x2, y2, o = {}) {
  const col = o.color || C.ink,
    sw = (o.width || 1) * STROKE;
  // the point the head comes from: the bend of a curved arrow
  const [fromX, fromY] = o.curve ?? [x1, y1];
  const a = Math.atan2(y2 - fromY, x2 - fromX),
    L = 3.2 + 1.6 * sw,
    hw = L * 0.42;
  const bx = x2 - L * Math.cos(a),
    by = y2 - L * Math.sin(a);
  const d = o.curve ? spline([[x1, y1], o.curve, [x2, y2]]) : `M${x1},${y1} L${bx},${by}`;
  S.add(el("path", { d, stroke: col, "stroke-width": +sw.toFixed(3), fill: "none" }));
  S.add(
    el("polygon", {
      points: `${x2},${y2} ${bx - hw * Math.sin(a)},${by + hw * Math.cos(a)} ${bx + hw * Math.sin(a)},${by - hw * Math.cos(a)}`,
      fill: col,
    }),
  );
}
/** @type {(S: Surface, x1: number, y1: number, x2: number, y2: number, o?: { color?: string, width?: number, dash?: string }) => void} */
export function dashed(S, x1, y1, x2, y2, o = {}) {
  S.add(
    el("line", {
      x1,
      y1,
      x2,
      y2,
      stroke: o.color || C.muted,
      "stroke-width": o.width || 0.9,
      "stroke-dasharray": o.dash || "2.5 2",
      "stroke-linecap": "round",
    }),
  );
}
/** @type {(S: Surface, k: ClassName, x: number, y: number, w?: number, h?: number) => void} */
export function swatch(S, k, x, y, w = 10, h = 10) {
  S.add(el("rect", { x, y, width: w, height: h, fill: C.white }));
  S.add(S.draw.rectangle(x, y, w, h, { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7 }));
}
// Label chip: swatch + name. Returns width.
/** @type {(S: Surface, k: ClassName, x: number, y: number, o?: { size?: number, h?: number }) => number} */
export function chip(S, k, x, y, o = {}) {
  const label = CLS[k].name;
  const t = text1(S, 0, 0, label, { size: o.size || 7.5, weight: 500 });
  const tw = t.getComputedTextLength();
  t.remove();
  const h = o.h || 15,
    w = tw + 24;
  S.add(S.draw.rectangle(x, y, w, h, { fill: C.panel, fillStyle: "solid", stroke: C.ink, strokeWidth: 0.9 }));
  swatch(S, k, x + 4, y + (h - 8) / 2, 8, 8);
  text(S, x + 16, y + h / 2 + 0.3, label, { size: o.size || 7.5, weight: 500, color: C.ink });
  return w;
}
