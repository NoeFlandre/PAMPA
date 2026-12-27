// One real place: its OpenStreetMap polygon, a corpus sentence, a geotagged photo taken inside it with its two
// captions, and the EUNIS / WorldCover labels of both. Width 454 pt. Uses the helpers of ../lib.js. DATA is
// data.json, which ../read_data.py reads from the published datasets.
import { C, dashed, docIcon, el, FONT, mkSvg, percent, pin, text1 } from "../lib.js";
import DATA from "./data.json" with { type: "json" };

/** @import { Point, Surface, Words } from "../lib.js" */

const TW = 454;
// The photo travels inside the drawing.
const PHOTO = `data:image/jpeg;base64,${(await (await fetch(new URL("photo.jpg", import.meta.url))).bytes()).toBase64()}`;

// word-wrap a string into lines no wider than w (measured in the page)
/** @type {(S: Surface, s: string, w: number, o: Words) => string[]} */
function wrap(S, s, w, o) {
  const words = s.split(" "),
    lines = [];
  let cur = "";
  /** @type {(t: string) => number} */
  const meas = (t) => {
    const n = text1(S, 0, -50, t, o);
    const L = n.getComputedTextLength();
    n.remove();
    return L;
  };
  for (const wd of words) {
    const t = cur ? `${cur} ${wd}` : wd;
    if (meas(t) > w && cur) {
      lines.push(cur);
      cur = wd;
    } else cur = t;
  }
  if (cur) lines.push(cur);
  return lines;
}
/** @type {(S: Surface, x: number, y: number, s: string, w: number, o: Words & { lh?: number }) => number} */
function para(S, x, y, s, w, o) {
  const lh = o.lh || (o.size || 7) * 1.25,
    ls = wrap(S, s, w, o);
  ls.forEach((l, i) => {
    text1(S, x, y + i * lh, l, o);
  });
  return ls.length * lh;
}
// small filled chip with white text (model names)
/** @type {(S: Surface, x: number, y: number, s: string) => number} */
function tag(S, x, y, s) {
  const t = text1(S, 0, -50, s, { size: 6, weight: 600 });
  const w = t.getComputedTextLength() + 8;
  t.remove();
  S.add(S.draw.rectangle(x, y - 5, w, 10, { fill: C.accent, fillStyle: "solid", stroke: "none" }));
  text1(S, x + w / 2, y + 0.3, s, { size: 6, weight: 600, color: C.white, anchor: "middle" });
  return w;
}

// The real OSM polygon (lon/lat rings) drawn into box (x, y, w, h), with the photo pin. Returns pin position.
/** @type {(S: Surface, x: number, y: number, w: number, h: number) => Point} */
function placeMap(S, x, y, w, h) {
  const all = DATA.polygon.rings.flat();
  const lat0 = all.reduce((a, p) => a + p[1], 0) / all.length,
    k = Math.cos((lat0 * Math.PI) / 180);
  const xs = all.map((p) => p[0] * k),
    ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs),
    x1 = Math.max(...xs),
    y0 = Math.min(...ys),
    y1 = Math.max(...ys);
  const pad = 0.1,
    sc = Math.min(w / ((x1 - x0) * (1 + 2 * pad)), h / ((y1 - y0) * (1 + 2 * pad)));
  const cx = x + w / 2,
    cy = y + h / 2,
    mx = (x0 + x1) / 2,
    my = (y0 + y1) / 2;
  /** @type {(lon: number, lat: number) => Point} */
  const P = (lon, lat) => [cx + (lon * k - mx) * sc, cy - (lat - my) * sc];
  // paper + faint heath tint inside the polygon
  S.add(S.draw.rectangle(x, y, w, h, { fill: C.panel, fillStyle: "solid", stroke: "none" }));
  for (const r of DATA.polygon.rings) {
    const pts = r.map((p) => P(p[0], p[1]));
    S.add(el("polygon", { points: pts.map((p) => p.join(",")).join(" "), fill: C.white }));
    S.add(S.draw.polygon(pts, { fill: C.light, fillStyle: "tint", stroke: C.accent, strokeWidth: 1.8 }));
  }
  // scale bar: 200 m
  const m200 = (200 / 111320) * sc; // degrees of latitude per 200 m, times scale
  const sbx = x + 6,
    sby = y + h - 7;
  S.add(S.draw.line(sbx, sby, sbx + m200, sby, { stroke: C.ink, strokeWidth: 1 }));
  for (const t of [sbx, sbx + m200]) S.add(S.draw.line(t, sby - 2, t, sby + 2, { stroke: C.ink, strokeWidth: 0.8 }));
  text1(S, sbx + m200 + 4, sby, "200 m", { size: 6, color: C.muted });
  // north arrow
  const nx = x + w - 9,
    ny = y + 9;
  S.add(
    el("path", {
      d: `M${nx},${ny - 5} L${nx + 2.6},${ny + 3} L${nx},${ny + 1.5} L${nx - 2.6},${ny + 3} Z`,
      fill: C.ink,
    }),
  );
  text1(S, nx, ny + 9, "N", { size: 5.5, anchor: "middle", color: C.muted, weight: 600 });
  const [px, py] = P(DATA.photo.lon, DATA.photo.lat);
  pin(S, px, py, 0.9);
  return [px, py];
}

/** @type {(S: Surface, x: number, y: number, w: number) => number} */
function photoBox(S, x, y, w) {
  const h = (w * 533) / 800;
  S.add(el("image", { href: PHOTO, x, y, width: w, height: h, preserveAspectRatio: "xMidYMid slice" }));
  S.add(S.draw.rectangle(x, y, w, h, { stroke: C.ink, strokeWidth: 1.1 }));
  return h;
}

// one label row: scheme | polygon chip (share) | tick | photo chip
/** @type {(S: Surface, x: number, y: number, scheme: string, labels: { polygon: string, share: number, photo: string }) => void} */
function labelRow(S, x, y, scheme, { polygon, share, photo }) {
  const cw = 92,
    h = 13;
  text1(S, x, y + h / 2 + 0.3, scheme, { size: 6.8, weight: 600, color: C.muted });
  const ax = x + 44;
  /** @type {[number, string][]} */
  const chips = [
    [ax, `${polygon}  ${percent(share)}`],
    [ax + cw + 18, photo],
  ];
  for (const [bx, lab] of chips) {
    S.add(S.draw.rectangle(bx, y, cw, h, { fill: C.panel, fillStyle: "solid", stroke: C.ink, strokeWidth: 0.8 }));
    text1(S, bx + cw / 2, y + h / 2 + 0.3, lab, { size: 6.8, weight: 500, anchor: "middle" });
  }
  S.add(
    el(
      "text",
      {
        x: ax + cw + 9,
        y: y + h / 2 + 0.3,
        "font-family": FONT,
        "font-size": 9,
        "font-weight": 600,
        fill: C.accent,
        "text-anchor": "middle",
        "dominant-baseline": "middle",
      },
      "=",
    ),
  );
}

/** @type {(S: Surface, x: number, y: number, w: number) => void} */
function sentenceCard(S, x, y, w) {
  const s = DATA.sentence;
  docIcon(S, x, y, 20, 15, { lines: 2 });
  text1(S, x + 26, y + 4, "Wikipedia (de)", { size: 6.6, weight: 600, color: C.muted });
  let tx = x + 26,
    ty = y + 14;
  tx += tag(S, tx, ty, "LFM2.5: relevant") + 4;
  tag(S, tx, ty, "Gemma: relevant");
  let yy = y + 26;
  yy += para(S, x, yy, `"${s.text}"`, w, { size: 7.6, weight: 500 });
  yy += 1;
  para(S, x, yy, `"${s.text_en}"`, w, { size: 7, color: C.muted, italic: true });
}

/** @type {(S: Surface, x: number, y: number, w: number) => void} */
function captions(S, x, y, w) {
  let yy = y;
  for (const [name, ex] of [
    ["Gemma 4", DATA.captions.gemma4],
    ["LFM3-VL", DATA.captions.lfm3_vl],
  ]) {
    tag(S, x, yy + 1, name);
    yy += 11;
    yy += para(S, x, yy, ex, w, { size: 6.8, lh: 8.2 }) + 4;
  }
}

// Map on the left, sentence top right, photo and captions in the middle, labels at the bottom.
function teaser() {
  const H = 208,
    S = mkSvg(TW, H);
  // header (map column only)
  text1(S, 6, 8, "Süderlügumer Binnendünen", { size: 8.4, weight: 600 });
  text1(S, 6, 18, "nature reserve, Schleswig-Holstein, Germany", { size: 6.3, color: C.muted });
  text1(S, 6, 26.5, `OSM ${DATA.polygon.id} · ${(DATA.polygon.area_m2 / 1e6).toFixed(2)} km²`, {
    size: 6.3,
    color: C.muted,
  });
  const [px, py] = placeMap(S, 6, 34, 140, 140);
  text1(S, 76, 183, "OpenStreetMap polygon and photo location", { size: 6.2, color: C.muted, anchor: "middle" });
  // sentence
  const sx = 162,
    sw = TW - sx - 6;
  sentenceCard(S, sx, 4, sw);
  dashed(S, 146, 52, sx - 4, 24, { color: C.accent, width: 1 });
  // photo + captions
  const py0 = 60,
    pw = 112;
  const ph = photoBox(S, sx, py0, pw);
  text1(S, sx, py0 + ph + 6, "Photo: Nightflyer, Wikimedia Commons, CC BY-SA 4.0", { size: 5.6, color: C.muted });
  dashed(S, px + 4, py - 9, sx - 4, py0 + ph / 2, { color: C.accent, width: 1 });
  captions(S, sx + pw + 10, py0 + 2, TW - (sx + pw + 10) - 6);
  // labels
  const ly = 162;
  text1(S, sx + 44 + 46, ly, "polygon (largest share)", { size: 6.2, color: C.muted, anchor: "middle" });
  text1(S, sx + 44 + 110 + 46, ly, "photo (pixel)", { size: 6.2, color: C.muted, anchor: "middle" });
  labelRow(S, sx, ly + 5, "EUNIS", DATA.labels.eunis);
  labelRow(S, sx, ly + 23, "WorldCover", DATA.labels.worldcover);
  return S;
}

export const FIGURES = { figure: teaser };
