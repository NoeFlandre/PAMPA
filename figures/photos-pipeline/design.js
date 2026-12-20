// Geotagged photos pipeline: platforms to captions and embeddings. Width 454 pt. Uses the helpers of ../lib.js.
const PW = 454;

// ---------- small check / cross marks ----------
function tick(S, mx, my, s = 1) {
  S.add(el('path', { d: `M${mx - 2.6 * s},${my} l${2 * s},${2.2 * s} l${3.4 * s},${-4.6 * s}`, stroke: C.accent, 'stroke-width': 1.4, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
}

// ---------- icons (centred on cx, cy) ----------
const pi = {
  ring(S, cx, cy, r) { S.add(S.rc.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: 'solid', roughness: 0.6 })); },
  // photo sharing: a small camera
  camera(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    const w = r * 1.1, h = r * 0.75;
    S.add(el('rect', { x: cx - w / 2, y: cy - h / 2 + 0.6, width: w, height: h, rx: 1, fill: 'none', stroke: C.ink, 'stroke-width': 0.8 }));
    S.add(el('rect', { x: cx - w * 0.18, y: cy - h / 2 - 0.8, width: w * 0.36, height: 1.4, fill: C.ink }));
    S.add(el('circle', { cx, cy: cy + 0.6, r: h * 0.28, fill: C.accent }));
  },
  // street-level: a road vanishing to the horizon
  road(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    S.add(el('path', { d: `M${cx - r * 0.6},${cy + r * 0.55} L${cx - 0.6},${cy - r * 0.35} M${cx + r * 0.6},${cy + r * 0.55} L${cx + 0.6},${cy - r * 0.35}`, stroke: C.ink, 'stroke-width': 0.8, fill: 'none', 'stroke-linecap': 'round' }));
    S.add(el('path', { d: `M${cx},${cy + r * 0.5} L${cx},${cy + r * 0.25} M${cx},${cy + r * 0.05} L${cx},${cy - r * 0.12}`, stroke: C.accent, 'stroke-width': 0.9, 'stroke-linecap': 'round' }));
    S.add(el('line', { x1: cx - r * 0.75, y1: cy - r * 0.35, x2: cx + r * 0.75, y2: cy - r * 0.35, stroke: C.muted, 'stroke-width': 0.6 }));
  },
  // media archive: W
  wiki(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    S.add(el('text', { x: cx, y: cy + r * 0.42, 'text-anchor': 'middle', 'font-family': 'Kalam', 'font-weight': 600, 'font-size': r * 1.2, fill: C.ink }, 'W'));
  },
  // citizen science: a leaf
  leaf(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    const a = r * 0.55;
    S.add(el('path', { d: `M${cx - a},${cy + a} C${cx - a},${cy - a * 0.4} ${cx - a * 0.2},${cy - a} ${cx + a},${cy - a} C${cx + a},${cy + a * 0.2} ${cx + a * 0.3},${cy + a} ${cx - a},${cy + a} Z`, fill: C.accent, stroke: 'none', opacity: 0.85 }));
    S.add(el('path', { d: `M${cx - a},${cy + a} L${cx + a * 0.55},${cy - a * 0.55}`, stroke: C.white, 'stroke-width': 0.6 }));
  },
  // camera trap: a box strapped to a trunk
  trap(S, cx, cy, r = 7) {
    pi.ring(S, cx, cy, r);
    S.add(el('line', { x1: cx - r * 0.45, y1: cy - r * 0.8, x2: cx - r * 0.45, y2: cy + r * 0.8, stroke: C.muted, 'stroke-width': 1.6 }));
    S.add(el('rect', { x: cx - r * 0.3, y: cy - r * 0.4, width: r * 0.8, height: r * 0.8, rx: 0.8, fill: C.white, stroke: C.ink, 'stroke-width': 0.8 }));
    S.add(el('circle', { cx: cx + r * 0.1, cy, r: r * 0.17, fill: C.accent }));
  },
  platforms(S, cx, ys, r = 7) {
    const ks = ['camera', 'road', 'wiki', 'leaf', 'trap'];
    ks.forEach((k, i) => pi[k](S, cx, ys[i], r));
  },
  // H3 cells, one crowded and capped (kept dots in accent, dropped ones hollow)
  hexes(S, cx, cy, r = 11) {
    const hex = (x, y, o) => S.add(S.rc.polygon([0, 1, 2, 3, 4, 5].map(i => [x + r * Math.cos(i * Math.PI / 3), y + r * Math.sin(i * Math.PI / 3)]), { stroke: C.ink, strokeWidth: 0.8, roughness: 0.6, ...o }));
    const dx = 1.5 * r, dy = Math.sqrt(3) / 2 * r;
    const cells = [[cx - dx, cy - dy], [cx - dx, cy + dy], [cx, cy], [cx + dx, cy - dy], [cx + dx, cy + dy], [cx, cy - 2 * dy], [cx, cy + 2 * dy]];
    cells.forEach(([x, y], i) => hex(x, y, i === 2 ? { fill: C.panel, fillStyle: 'solid', stroke: C.accent, strokeWidth: 1.4 } : {}));
    // scattered photos in quiet cells
    const few = [[-dx - 3, -dy - 2], [-dx + 3, -dy + 3], [-dx + 1, dy + 1], [dx - 2, -dy + 1], [dx + 3, dy - 2], [dx - 3, dy + 3], [2, -2 * dy + 1], [-3, 2 * dy - 1], [3, 2 * dy + 2]];
    for (const [u, v] of few) S.add(el('circle', { cx: cx + u, cy: cy + v, r: 1.1, fill: C.accent }));
    // crowded cell: some kept, some over the cap
    let k = 0;
    for (let j = -2; j <= 2; j++) for (let i = -2; i <= 2; i++) {
      const x = cx + i * 3.4 + (j % 2 ? 1.7 : 0), y = cy + j * 3.1;
      if (Math.hypot(x - cx, y - cy) > r * 0.78) continue;
      const kept = (k++ % 3) !== 2;
      S.add(el('circle', kept ? { cx: x, cy: y, r: 1.1, fill: C.accent } : { cx: x, cy: y, r: 1.0, fill: C.white, stroke: C.muted, 'stroke-width': 0.5 }));
    }
  },
  // one photo: frame, hills, sun
  photo(S, cx, cy, w = 38, h = 30) {
    const x = cx - w / 2, y = cy - h / 2;
    S.add(S.rc.rectangle(x, y, w, h, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 1 }));
    S.add(S.rc.polygon([[x + 3, y + h - 3], [x + w * 0.35, y + h * 0.42], [x + w * 0.55, y + h * 0.65], [x + w * 0.72, y + h * 0.5], [x + w - 3, y + h - 3]], { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.4, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1, roughness: 0.7 }));
    S.add(el('circle', { cx: x + w * 0.76, cy: y + h * 0.27, r: 2.6, fill: C.light }));
  },
  // a caption: document with a model chip
  caption(S, x, y, name, o = {}) {
    const w = o.w || 34, h = o.h || 20;
    docIcon(S, x, y, w, h, { lines: 2 });
    const cw = o.cw || 24;
    S.add(S.rc.rectangle(x + w - cw + 6, y - 5, cw, 10, { fill: C.accent, fillStyle: 'solid', stroke: 'none', roughness: 0.4 }));
    text(S, x + w - cw / 2 + 6, y + 0.3, name, { size: 6, weight: 600, color: C.white, anchor: 'middle' });
  },
  vector(S, x, y, seed = 0, n = 5, k = 1) {
    for (let j = 0; j < n; j++) S.add(el('rect', { x: x + j * 5.2 * k, y, width: 4.2 * k, height: 5.6 * k, fill: [C.accent, C.light, C.panel, C.muted, C.accent][(seed + j) % 5], stroke: C.ink, 'stroke-width': 0.3 }));
  },
  // cosine: two rays and the angle between them
  cosine(S, cx, cy, s = 22) {
    const ox = cx - s / 2, oy = cy + s * 0.32;
    const a1 = -0.62, a2 = -0.22, L = s;
    S.add(S.rc.line(ox, oy, ox + L * Math.cos(a1), oy + L * Math.sin(a1), { stroke: C.accent, strokeWidth: 1.3, roughness: 0.5 }));
    S.add(S.rc.line(ox, oy, ox + L * Math.cos(a2), oy + L * Math.sin(a2), { stroke: C.accent, strokeWidth: 1.3, roughness: 0.5 }));
    const R = s * 0.48;
    S.add(el('path', { d: `M${ox + R * Math.cos(a1)},${oy + R * Math.sin(a1)} A${R},${R} 0 0 1 ${ox + R * Math.cos(a2)},${oy + R * Math.sin(a2)}`, stroke: C.ink, 'stroke-width': 0.8, fill: 'none' }));
    S.add(el('circle', { cx: ox, cy: oy, r: 1.3, fill: C.ink }));
  },
  // image embedding (SigLIP2) + landscape score gauge
  score(S, x, y, w = 26, v = 0.72) {
    S.add(S.rc.rectangle(x, y, w, 6, { stroke: C.ink, strokeWidth: 0.7, fill: C.white, fillStyle: 'solid', roughness: 0.4 }));
    S.add(el('rect', { x: x + 0.8, y: y + 0.8, width: (w - 1.6) * v, height: 4.4, fill: C.light }));
  },
  pennant(S, x, y, s = 1) {
    S.add(el('line', { x1: x, y1: y - 4 * s, x2: x, y2: y + 4 * s, stroke: C.ink, 'stroke-width': 0.8, 'stroke-linecap': 'round' }));
    S.add(el('path', { d: `M${x},${y - 4 * s} L${x + 5 * s},${y - 2.2 * s} L${x},${y - 0.4 * s} Z`, fill: C.accent }));
  },
};

// flag table: rows of chips with a pennant, the caption agreement stored alongside
const FLAGS = ['360°', 'location', 'aerial', 'not a photo'];
function flagTable(S, x, y0, o = {}) {
  const w = o.w || 62, h = o.h || 12, gap = o.gap || 4;
  FLAGS.forEach((f, i) => {
    const y = y0 + i * (h + gap);
    S.add(S.rc.rectangle(x, y, w, h, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.8, roughness: 0.6 }));
    pi.pennant(S, x + 7, y + h / 2 + 0.6, 0.95);
    text(S, x + 15, y + h / 2 + 0.3, f, { size: 6.4, weight: 500 });
  });
  return { h: FLAGS.length * (h + gap) - gap };
}
function stat(S, x, y, big, small, o = {}) {
  text(S, x, y, big, { size: o.size || 10, weight: 600, color: o.color || C.accent, anchor: o.anchor || 'middle' });
  if (small) text(S, x, y + (o.size || 10) * 0.95, small, { size: 6.8, color: C.muted, anchor: o.anchor || 'middle' });
}

// Shared worked example (B and D). opt.siglip adds the image embedding branch.
function example(opt = {}) {
  const H = 136, S = mkSvg(PW, H), cy = 60;
  const hy = 12;                                   // header row
  // 1. eight platforms (five kinds)
  const px = 16, ys = [cy - 36, cy - 18, cy, cy + 18, cy + 36];
  pi.platforms(S, px, ys, 7.2);
  // 2. density cap on H3 cells
  const hx = 78;
  for (const y of ys) arrow(S, px + 10, y, hx - 26, cy + (y - cy) * 0.35, { width: 0.8, color: C.muted });
  pi.hexes(S, hx, cy, 10.5);
  text(S, hx, hy, '1,000 per platform per cell', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
  // 3. a stored photo
  const phx = 158;
  arrow(S, hx + 22, cy, phx - 23, cy, { width: 0.8, color: C.muted });
  pi.photo(S, phx, cy, 38, 30);
  // 4. two captions
  const cx0 = opt.siglip ? 214 : 212, cys = opt.siglip ? [cy - 6, cy + 30] : [cy - 22, cy + 18];
  for (const y of cys) arrow(S, phx + 21, cy + (y - cy) * 0.15, cx0 - 4, y + 10, { width: 0.8, color: C.muted });
  pi.caption(S, cx0, cys[0], 'Gemma', { cw: 25 });
  pi.caption(S, cx0, cys[1], 'LFM', { cw: 19 });
  // 5. Harrier vectors
  const vx = cx0 + 54;
  cys.forEach((y, i) => { arrow(S, cx0 + 37, y + 10, vx - 4, y + 10, { width: 0.8, color: C.muted }); pi.vector(S, vx, y + 7.2, i * 2); });
  text(S, vx + 12.5, hy, 'Harrier', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
  // 6. cosine of the two
  const kx = vx + 64, ky = (cys[0] + cys[1]) / 2 + 10;
  for (const y of cys) arrow(S, vx + 29, y + 10, kx - 14, ky + (y + 10 - ky) * 0.3, { width: 0.8, color: C.muted });
  pi.cosine(S, kx, ky, 22);
  text(S, kx, hy, 'cosine', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
  // optional SigLIP2 branch
  if (opt.siglip) {
    const sy = cy - 36;
    arrow(S, phx + 4, cy - 16, cx0 - 4, sy + 3, { width: 0.8, color: C.muted, curve: [phx + 10, sy + 3] });
    pi.vector(S, cx0, sy, 3, 5);
    pi.score(S, cx0 + 31, sy - 0.2, 26, 0.72);
    text(S, cx0 + 62, sy + 3, 'SigLIP2 · landscape', { size: 6.3, weight: 500, color: C.muted });
  }
  // 7. flags (photo, coordinates, captions) — dashed feed from the photo
  const fx = PW - 72, fy = cy - 30;
  arrow(S, kx + 13, ky, fx - 4, ky, { width: 0.8, color: C.muted });
  const ft = flagTable(S, fx, fy, { w: 64 });
  text(S, fx + 32, hy, 'flags', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
  // stats
  const by = H - 18;
  stat(S, px + 4, by, '8', 'platforms');
  stat(S, phx, by, '8.9M', 'photos');
  stat(S, kx - 12, by, '0.86', 'same', { size: 9 });
  stat(S, kx + 13, by, '0.73', 'random', { size: 9, color: C.muted });
  text(S, fx + 32, fy + ft.h + 9, 'flagged, not removed', { size: 6.3, color: C.muted, anchor: 'middle' });
  return S;
}


// Final design: worked example with the image branch, ending at the embeddings.
function finalDesign() {
  const H = 132, S = mkSvg(PW, H), cy = 58, hy = 10, M = { width: 0.8, color: C.muted };
  // 1. eight platforms (five kinds)
  const px = 20, ys = [cy - 38, cy - 19, cy, cy + 19, cy + 38];
  pi.platforms(S, px, ys, 7.6);
  // 2. density cap on H3 cells
  const hx = 106;
  for (const y of ys) arrow(S, px + 11, y, hx - 29, cy + (y - cy) * 0.35, M);
  pi.hexes(S, hx, cy, 11.5);
  text(S, hx, hy, '1,000 per platform per cell', { size: 6.5, weight: 500, anchor: 'middle', color: C.muted });
  // 3. a stored photo
  const phx = 224;
  arrow(S, hx + 25, cy, phx - 27, cy, M);
  pi.photo(S, phx, cy, 44, 34);
  // 4. image branch: SigLIP2 embedding + landscape score
  const cx0 = 304, sy = cy - 40;
  arrow(S, phx + 4, cy - 18, cx0 - 4, sy + 3.5, { ...M, curve: [phx + 10, sy + 3.5] });
  pi.vector(S, cx0, sy, 3, 6, 1.15);
  pi.score(S, cx0 + 40, sy + 0.2, 30, 0.72);
  text(S, cx0 + 76, sy + 3.6, 'SigLIP2 · landscape', { size: 6.5, weight: 500, color: C.muted });
  // 5. two captions, each embedded by Harrier
  const cys = [cy - 8, cy + 28], vx = cx0 + 72;
  for (const y of cys) arrow(S, phx + 24, cy + (y - cy) * 0.2, cx0 - 4, y + 11, M);
  pi.caption(S, cx0, cys[0], 'Gemma', { w: 40, h: 22, cw: 27 });
  pi.caption(S, cx0, cys[1], 'LFM', { w: 40, h: 22, cw: 20 });
  cys.forEach((y, i) => { arrow(S, cx0 + 50, y + 11, vx - 4, y + 11, M); pi.vector(S, vx, y + 7.8, i * 2, 6, 1.15); });
  text(S, vx + 46, (cys[0] + cys[1]) / 2 + 11, 'Harrier', { size: 6.5, weight: 500, color: C.muted });
  S.add(el('path', { d: `M${vx + 43},${cys[0] + 11} q4,0 4,8 v${(cys[1] - cys[0]) / 2 - 16} M${vx + 43},${cys[1] + 11} q4,0 4,-8 v${-((cys[1] - cys[0]) / 2 - 16)}`, stroke: C.muted, 'stroke-width': 0.7, fill: 'none' }));
  // stats
  const by = H - 16;
  stat(S, px + 4, by, '8', 'platforms');
  stat(S, phx, by, '8.9M', 'photos');
  return S;
}

const DESIGNS = {

  // Final: D without the cosine and flag stages.
  E_final() { return finalDesign(); },


  // A. One straight line of stations, numbers below.
  A_strip() {
    const H = 100, S = mkSvg(PW, H), cy = 40;
    const st = [
      ['platforms', (x) => { pi.camera(S, x - 9, cy - 8, 6.5); pi.road(S, x + 9, cy - 8, 6.5); pi.leaf(S, x - 9, cy + 9, 6.5); pi.trap(S, x + 9, cy + 9, 6.5); }],
      ['cap per platform per cell', (x) => pi.hexes(S, x, cy, 8.4)],
      ['photo', (x) => pi.photo(S, x, cy, 30, 24)],
      ['captions ×2', (x) => { pi.caption(S, x - 15, cy - 14, 'Gemma', { w: 26, h: 14, cw: 23 }); pi.caption(S, x - 11, cy + 3, 'LFM', { w: 26, h: 14, cw: 17 }); }],
      ['Harrier', (x) => { pi.vector(S, x - 13, cy - 8, 0); pi.vector(S, x - 13, cy + 3, 2); }],
      ['cosine', (x) => pi.cosine(S, x, cy, 22)],
      ['flags', (x) => { for (let i = 0; i < 3; i++) { S.add(S.rc.rectangle(x - 13, cy - 13 + i * 9, 26, 7, { fill: C.white, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.7, roughness: 0.5 })); pi.pennant(S, x - 8, cy - 9 + i * 9, 0.7); } }],
    ];
    const x0 = 30, step = (PW - 60) / 6;
    st.forEach(([lab, f], i) => {
      const cx = x0 + i * step;
      S.add(S.rc.circle(cx, cy, 48, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.5 }));
      f(cx);
      text(S, cx, cy + 33, lab, { size: 7, anchor: 'middle', weight: 500 });
      if (i < 6) arrow(S, cx + 26, cy, cx + step - 26, cy, { width: 0.9 });
    });
    stat(S, x0, 86, '8', '', { size: 9.5 });
    stat(S, x0 + step, 86, '1,000', 'per H3 cell', { size: 9.5 });
    stat(S, x0 + 2 * step, 86, '8.9M', '', { size: 9.5 });
    stat(S, x0 + 5 * step - 11, 86, '0.86', 'same', { size: 9.5 });
    stat(S, x0 + 5 * step + 13, 86, '0.73', 'random', { size: 9.5, color: C.muted });
    return S;
  },

  // B. Worked example: one photo through the pipeline (same layout as the corpus figure).
  B_example() { return example(); },

  // C. Two rows: collect photos, then describe them.
  C_two_rows() {
    const H = 170, S = mkSvg(PW, H), r1 = 44, r2 = 128;
    S.add(S.rc.rectangle(4, 4, PW - 8, 82, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.5 }));
    text(S, 12, 14, 'photos', { size: 7, weight: 600, color: C.accent });
    text(S, 12, 96, 'text', { size: 7, weight: 600, color: C.accent });
    const ys = [r1 - 28, r1 - 14, r1, r1 + 14, r1 + 28];
    pi.platforms(S, 60, ys, 6.2);
    arrow(S, 74, r1, 150, r1); stat(S, 112, r1 - 16, '8', 'platforms');
    pi.hexes(S, 182, r1, 10);
    arrow(S, 208, r1, 292, r1); stat(S, 250, r1 - 16, '1,000', 'per H3 cell');
    pi.photo(S, 320, r1, 36, 28);
    stat(S, 385, r1 - 4, '8.9M', 'photos');
    arrow(S, 340, r1 + 16, 410, r2 - 16, { curve: [420, r1 + 30] });
    // bottom row, right to left
    pi.caption(S, 388, r2 - 26, 'Gemma', { cw: 25 }); pi.caption(S, 388, r2 + 6, 'LFM', { cw: 19 });
    text(S, 405, r2 + 38, 'captions', { size: 7, anchor: 'middle', weight: 500 });
    arrow(S, 380, r2, 300, r2);
    pi.vector(S, 268, r2 - 8, 0); pi.vector(S, 268, r2 + 3, 2);
    text(S, 281, r2 + 38, 'Harrier', { size: 7, anchor: 'middle', weight: 500 });
    arrow(S, 262, r2, 196, r2);
    pi.cosine(S, 178, r2, 22);
    text(S, 178, r2 + 38, 'cosine', { size: 7, anchor: 'middle', weight: 500 });
    stat(S, 216, r2 - 22, '0.86', 'same', { size: 9 }); stat(S, 244, r2 - 22, '0.73', 'random', { size: 9, color: C.muted });
    arrow(S, 160, r2, 110, r2);
    flagTable(S, 38, r2 - 31, { w: 64, h: 11, gap: 3.5 });
    text(S, 70, r2 + 38, 'flags', { size: 7, anchor: 'middle', weight: 500 });
    return S;
  },

  // D. Worked example with the image branch (SigLIP2 embedding + landscape score).
  D_example_siglip() { return example({ siglip: true }); },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'E_final';
