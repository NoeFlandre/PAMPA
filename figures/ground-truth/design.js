// Ground truth: a sentence takes the classes of its polygon, a photo the class of its pixel. Width 454 pt.
import {
  C,
  CLS,
  cameraIcon,
  chip,
  classAt,
  dashed,
  docIcon,
  el,
  landMap,
  mkSvg,
  osmOutline,
  PHOTO,
  pin,
  pixelBox,
  shares,
  text,
} from "../lib.js";
import NUMBERS from "../numbers.json" with { type: "json" };

const W = 454;
const SH = shares(); // e.g. [['tree',52],['grass',41],['built',7]]
const PC = classAt(PHOTO); // class under the photo pixel
const MIN = 100 * NUMBERS.settings.class_min_share; // a class counts from this share of the polygon, in %

// Two panels side by side: multi-label (left) and single-label (right).
function twoPanels() {
  const H = 178,
    S = mkSvg(W, H),
    pw = 220;
  for (const x0 of [2, 232])
    S.add(S.draw.rectangle(x0, 2, pw, H - 4, { fill: C.panel, fillStyle: "solid", stroke: "none" }));
  // left: sentence
  docIcon(S, 12, 12, 26, 19, { lines: 2 });
  text(S, 44, 22, "sentence → OSM polygon", { size: 8, weight: 600 });
  const m1 = landMap(S, 12, 40, 100, 100, { veil: 0.6 });
  osmOutline(S, m1);
  // share bars
  const bx = 124,
    bw = 80,
    t10 = bx + (bw * MIN) / 100;
  let y = 50;
  for (const [k, s] of SH) {
    const off = s < MIN,
      L = Math.max(4, (bw * s) / 100);
    S.add(el("rect", { x: bx, y, width: L, height: 12, fill: C.white }));
    S.add(S.draw.rectangle(bx, y, L, 12, { ...CLS[k].o, stroke: off ? C.muted : C.ink, strokeWidth: 0.7 }));
    text(S, bx + L + 4, y + 6.5, `${s}%`, { size: 7, color: off ? C.muted : C.ink, weight: 500 });
    y += 22;
  }
  S.add(S.draw.line(t10, 44, t10, y - 4, { stroke: C.accent, strokeWidth: 1.2 }));
  text(S, t10, 38.5, `${MIN}%`, { size: 6.5, color: C.accent, weight: 600, anchor: "middle" });
  // legend: every class with a bar, the dropped one too
  let cx = 12;
  for (const [k] of SH) cx += chip(S, k, cx, 152) + 5;
  // right: photo
  cameraIcon(S, 243, 13, 25, 18);
  text(S, 274, 22, "photo → pixel", { size: 8, weight: 600 });
  const m2 = landMap(S, 242, 40, 100, 100, { grid: 10 });
  const c = m2.cell(...PHOTO);
  pixelBox(S, c);
  pin(S, c[0] + c[2] / 2, c[1] + c[3] / 2, 0.9);
  // zoomed pixel
  const zx = 372,
    zy = 66,
    zs = 44;
  dashed(S, c[0] + c[2], c[1], zx, zy, { color: C.accent });
  dashed(S, c[0] + c[2], c[1] + c[3], zx, zy + zs, { color: C.accent });
  S.add(el("rect", { x: zx, y: zy, width: zs, height: zs, fill: C.white }));
  S.add(S.draw.rectangle(zx, zy, zs, zs, { ...CLS[PC].o, stroke: C.accent, strokeWidth: 2 }));
  text(S, zx + zs / 2, zy + zs + 10, "100%", { size: 7, weight: 500, anchor: "middle" });
  chip(S, PC, 242, 152);
  return S;
}

export const FIGURES = { figure: twoPanels };
