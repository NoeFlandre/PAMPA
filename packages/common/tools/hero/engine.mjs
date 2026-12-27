// The clean vector style of the PAMPA dataset cards' hero images: the shapes a scene is made of, and the
// code that draws a scene as a self-contained SVG (the font is embedded), the file the Hugging Face cards show.
// Each dataset's scene is in scenes/, hero.mjs is the command line.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";

// The project's colours (its pampas green #4e7a2c in three shades, its ink, on white), drawn flat with thin
// strokes and Fira Sans labels, as the report's diagrams.
export const STYLE = {
  background: "#ffffff",
  ink: "#1f2a30",
  muted: "#7a8490",
  paper: "#f1f6eb",
  fills: {
    text: "#4e7a2c",
    photo: "#87c358",
    predict: "#2f4a1b",
    truth: "#4e7a2c",
    score: "#2f4a1b",
  },
  // A large shape takes a light tint of its role's colour: its lightness moved this share of the way to white.
  tint: 0.6,
  strokeWidth: 1.8,
  font: "Fira Sans",
};

/** @typedef {[number, number]} Point */
/** @typedef {keyof typeof STYLE.fills | "paper" | "ink"} Fill */
/** @typedef {{ x: number, y: number, value: string, size: number, bold?: boolean, muted?: boolean }} Label */
/**
 * @typedef {(
 *   | { kind: "box", x: number, y: number, w: number, h: number, fill?: Fill, solid?: boolean }
 *   | { kind: "ellipse", x: number, y: number, w: number, h: number, fill?: Fill, solid?: boolean, dashed?: boolean }
 *   | { kind: "polygon", points: Point[], fill?: Fill, solid?: boolean }
 *   | { kind: "line", points: Point[], strokeWidth: number }
 *   | { kind: "arrow", points: Point[] }
 *   | { kind: "dot", x: number, y: number, size: number }
 *   | { kind: "text" } & Label
 * )} Item
 */
/** @typedef {(x: number, y: number) => Item[]} Icon the items of an icon, from its top-left corner */
/** @typedef {{ width: number, height: number }} Size */

// One shape or label of the drawing, kept as data so the labels can be listed.
// A shape's ``fill`` is a role of STYLE.fills (a light tint of it), "paper", "ink" or none;
// ``solid`` fills a small shape with the role's full colour.
/** @type {(x: number, y: number, w: number, h: number, fill?: Fill, options?: { solid?: boolean }) => Item} */
export const box = (x, y, w, h, fill, options = {}) => ({
  kind: "box",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
/** @type {(x: number, y: number, w: number, h: number, fill?: Fill, options?: { solid?: boolean, dashed?: boolean }) => Item} */
export const ellipse = (x, y, w, h, fill, options = {}) => ({
  kind: "ellipse",
  x,
  y,
  w,
  h,
  fill,
  ...options,
});
/** @type {(points: Point[], fill?: Fill) => Item} */
export const polygon = (points, fill) => ({ kind: "polygon", points, fill });
/** @type {(points: Point[], strokeWidth?: number) => Item} */
export const line = (points, strokeWidth = STYLE.strokeWidth) => ({
  kind: "line",
  points,
  strokeWidth,
});
/** @type {(points: Point[]) => Item} */
export const arrow = (points) => ({ kind: "arrow", points });
/** @type {(x: number, y: number, size?: number) => Item} */
export const dot = (x, y, size = 14) => ({ kind: "dot", x, y, size });
/** @type {(x: number, y: number, value: string, size: number, options?: { bold?: boolean, muted?: boolean }) => Item} */
export const text = (x, y, value, size, options = {}) => ({
  kind: "text",
  x,
  y,
  value,
  size,
  ...options,
});
/** @type {(x: number, y: number, value: string) => Item} */
export const title = (x, y, value) => text(x, y, value, 24, { bold: true });
/** @type {(x: number, y: number, value: string) => Item} */
export const caption = (x, y, value) => text(x, y, value, 17, { muted: true });

/**
 * Every label of ``items``, in drawing order.
 * @type {(items: Item[]) => string[]}
 */
export function labelsOf(items) {
  return items.filter((item) => item.kind === "text").map((item) => item.value);
}

/**
 * Return ``items`` drawn on a ``width`` x ``height`` canvas as an SVG document.
 * @type {(items: Item[], size: Size) => string}
 */
export function heroSvg(items, { width, height }) {
  const body = items.map(draw).join("\n");
  return `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ${width} ${height}" width="${width}" height="${height}">
<style>${fontFace()}text{font-family:"${STYLE.font}",sans-serif;text-anchor:middle}</style>
<rect width="${width}" height="${height}" fill="${STYLE.background}"/>
${body}
</svg>
`;
}

/**
 * ``colour`` lighter, same hue and saturation: its lightness moved ``share`` of the way to white.
 * @type {(colour: string, share?: number) => string}
 */
export function tint(colour, share = STYLE.tint) {
  const [r, g, b] = [1, 3, 5].map((i) => parseInt(colour.slice(i, i + 2), 16) / 255);
  const [max, min] = [Math.max(r, g, b), Math.min(r, g, b)];
  const light = (max + min) / 2;
  const sat = max === min ? 0 : (max - min) / (1 - Math.abs(2 * light - 1));
  const hue =
    max === min
      ? 0
      : max === r
        ? ((g - b) / (max - min) + 6) % 6
        : max === g
          ? (b - r) / (max - min) + 2
          : (r - g) / (max - min) + 4;
  const l = light + (1 - light) * share;
  const chroma = (1 - Math.abs(2 * l - 1)) * sat;
  const x = chroma * (1 - Math.abs((hue % 2) - 1));
  const rgb = [
    [chroma, x, 0],
    [x, chroma, 0],
    [0, chroma, x],
    [0, x, chroma],
    [x, 0, chroma],
    [chroma, 0, x],
  ][Math.floor(hue)];
  return `#${rgb
    .map((c) =>
      Math.round((c + l - chroma / 2) * 255)
        .toString(16)
        .padStart(2, "0"),
    )
    .join("")}`;
}

/** @type {(fill?: Fill, solid?: boolean) => string} */
function fillOf(fill, solid = false) {
  if (!fill) return "none";
  if (fill === "paper" || fill === "ink") return STYLE[fill];
  return solid ? STYLE.fills[fill] : tint(STYLE.fills[fill]);
}

/** @type {(v: number) => number} */
const n = (v) => Number(v.toFixed(1));
/** @type {(list: Point[]) => string} */
const pairs = (list) => list.map(([x, y]) => `${n(x)},${n(y)}`).join(" ");
/** @type {(width?: number) => string} */
const stroke = (width = STYLE.strokeWidth) =>
  `stroke="${STYLE.ink}" stroke-width="${width}" stroke-linejoin="round" stroke-linecap="round"`;

/** @type {(item: Item) => string} */
function draw(item) {
  const fill = `fill="${"fill" in item ? fillOf(item.fill, item.solid) : "none"}"`;
  switch (item.kind) {
    case "box":
      return `<rect x="${item.x}" y="${item.y}" width="${item.w}" height="${item.h}" ${fill} ${stroke()}/>`;
    case "ellipse": {
      const dash = item.dashed ? ' stroke-dasharray="8 8"' : "";
      return `<ellipse cx="${item.x}" cy="${item.y}" rx="${item.w / 2}" ry="${item.h / 2}" ${fill} ${stroke()}${dash}/>`;
    }
    case "polygon":
      return `<polygon points="${pairs(item.points)}" ${fill} ${stroke()}/>`;
    case "line":
      return `<polyline points="${pairs(item.points)}" fill="none" ${stroke(item.strokeWidth)}/>`;
    case "dot":
      return `<circle cx="${item.x}" cy="${item.y}" r="${item.size / 2}" fill="${STYLE.ink}"/>`;
    case "arrow":
      return arrowShape(item.points);
    case "text":
      return label(item);
  }
}

// Catmull-Rom spline through ``p``, as cubic Beziers.
/** @type {(p: Point[]) => string} */
function spline(p) {
  let d = `M${n(p[0][0])},${n(p[0][1])}`;
  for (let i = 0; i < p.length - 1; i++) {
    const [p0, p1, p2, p3] = [p[i - 1] ?? p[i], p[i], p[i + 1], p[i + 2] ?? p[i + 1]];
    const c1 = [p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6];
    const c2 = [p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6];
    d += ` C${n(c1[0])},${n(c1[1])} ${n(c2[0])},${n(c2[1])} ${n(p2[0])},${n(p2[1])}`;
  }
  return d;
}

// A shaft through ``points`` (curved through three or more) and a small filled head.
/** @type {(points: Point[]) => string} */
function arrowShape(points) {
  const [[fromX, fromY], [tipX, tipY]] = points.slice(-2);
  const angle = Math.atan2(tipY - fromY, tipX - fromX);
  const [length, half] = [14, 5.5];
  const [baseX, baseY] = [tipX - length * Math.cos(angle), tipY - length * Math.sin(angle)];
  /** @type {Point[]} */
  const shaft = [...points.slice(0, -1), [baseX, baseY]];
  /** @type {Point[]} */
  const head = [
    [tipX, tipY],
    [baseX - half * Math.sin(angle), baseY + half * Math.cos(angle)],
    [baseX + half * Math.sin(angle), baseY - half * Math.cos(angle)],
  ];
  return `<path d="${spline(shaft)}" fill="none" ${stroke()}/><polygon points="${pairs(head)}" fill="${STYLE.ink}"/>`;
}

/** @type {(item: Label) => string} */
function label({ x, y, value, size, bold = false, muted = false }) {
  const weight = bold ? ' font-weight="600"' : "";
  const colour = muted ? STYLE.muted : STYLE.ink;
  const safe = value.replaceAll("&", "&amp;").replaceAll("<", "&lt;");
  return `<text x="${x}" y="${y}" font-size="${size}" fill="${colour}"${weight}>${safe}</text>`;
}

// Fira Sans (SIL Open Font License), regular and semibold, embedded so the SVG renders the same anywhere.
/** @type {() => string} */
function fontFace() {
  return [400, 600]
    .map((weight) => {
      const file = createRequire(import.meta.url).resolve(
        `@fontsource/fira-sans/files/fira-sans-latin-${weight}-normal.woff2`,
      );
      const data = readFileSync(file).toString("base64");
      return `@font-face{font-family:"${STYLE.font}";font-weight:${weight};src:url(data:font/woff2;base64,${data}) format("woff2")}`;
    })
    .join("");
}
