// Ground truth: a sentence takes the classes of its polygon, a photo the class of its pixel. Width 454 pt.
const W = 454;
const SH = shares();               // e.g. [['tree',52],['grass',41],['built',7]]
const PC = classAt(PHOTO);         // class under the photo pixel
const keep = SH.filter(([, s]) => s >= 10), drop = SH.filter(([, s]) => s < 10);

const DESIGNS = {

  // A. One shared map, both queries on it, outputs on the right.
  A_shared_map() {
    const H = 168, S = mkSvg(W, H);
    const m = landMap(S, 118, 12, 196, 144, { grid: 14 });
    const pts = osmOutline(S, m);
    const cell = m.cell(...PHOTO); pixelBox(S, cell);
    const [px, py] = [cell[0] + cell[2] / 2, cell[1] + cell[3] / 2];
    pin(S, px, py);
    // left: sources
    docIcon(S, 22, 30, 40, 30, { lines: 3 });
    text(S, 42, 70, 'sentence', { anchor: 'middle', size: 7.5, color: C.muted });
    cameraIcon(S, 25, 112, 36, 26);
    text(S, 43, 149, 'photo', { anchor: 'middle', size: 7.5, color: C.muted });
    dashed(S, 66, 45, pts[0][0] - 2, pts[0][1] + 2, { color: C.accent, width: 1.1 });
    dashed(S, 65, 126, px - 6, py - 4, { color: C.accent, width: 1.1 });
    // right: outputs
    const ox = 334;
    text(S, ox, 22, 'polygon  ≥ 10%', { size: 7, color: C.accent, weight: 600 });
    let y = 32;
    for (const [k, s] of keep) { chip(S, k, ox, y, { share: s }); y += 19; }
    for (const [k, s] of drop) { chip(S, k, ox, y, { share: s, off: true }); y += 19; }
    text(S, ox, 112, 'pixel', { size: 7, color: C.accent, weight: 600 });
    chip(S, PC, ox, 122);
    arrow(S, pts[2][0] + 5, pts[2][1] - 2, ox - 6, 40, { color: C.accent, curve: [300, 46] });
    arrow(S, px + 8, py, ox - 6, 129, { color: C.accent, curve: [px + 22, 128] });
    return S;
  },

  // B. Two panels side by side: multi-label (left) vs single-label (right).
  B_two_panels() {
    const H = 178, S = mkSvg(W, H), pw = 220;
    for (const x0 of [2, 232]) S.add(S.draw.rectangle(x0, 2, pw, H - 4, { fill: C.panel, fillStyle: 'solid', stroke: 'none' }));
    // left: sentence
    docIcon(S, 12, 12, 26, 19, { lines: 2 });
    text(S, 44, 22, 'sentence → OSM polygon', { size: 8, weight: 600 });
    const m1 = landMap(S, 12, 40, 100, 100, { veil: 0.6 });
    osmOutline(S, m1);
    // share bars
    const bx = 124, bw = 80, t10 = bx + bw * 0.10;
    let y = 50;
    for (const [k, s] of SH) {
      const off = s < 10, L = Math.max(4, bw * s / 100);
      S.add(el('rect', { x: bx, y, width: L, height: 12, fill: C.white }));
      S.add(S.draw.rectangle(bx, y, L, 12, { ...CLS[k].o, stroke: off ? C.muted : C.ink, strokeWidth: 0.7 }));
      text(S, bx + L + 4, y + 6.5, s + '%', { size: 7, color: off ? C.muted : C.ink, weight: 500 });
      y += 22;
    }
    S.add(S.draw.line(t10, 44, t10, y - 4, { stroke: C.accent, strokeWidth: 1.2 }));
    text(S, t10, 38.5, '10%', { size: 6.5, color: C.accent, weight: 600, anchor: 'middle' });
    // legend: every class with a bar, the dropped one too
    let cx = 12; for (const [k] of SH) cx += chip(S, k, cx, 152) + 5;
    // right: photo
    cameraIcon(S, 243, 13, 25, 18);
    text(S, 274, 22, 'photo → pixel', { size: 8, weight: 600 });
    const m2 = landMap(S, 242, 40, 100, 100, { grid: 10 });
    const c = m2.cell(...PHOTO); pixelBox(S, c);
    pin(S, c[0] + c[2] / 2, c[1] + c[3] / 2, 0.9);
    // zoomed pixel
    const zx = 372, zy = 66, zs = 44;
    dashed(S, c[0] + c[2], c[1], zx, zy, { color: C.accent });
    dashed(S, c[0] + c[2], c[1] + c[3], zx, zy + zs, { color: C.accent });
    S.add(el('rect', { x: zx, y: zy, width: zs, height: zs, fill: C.white }));
    S.add(S.draw.rectangle(zx, zy, zs, zs, { ...CLS[PC].o, stroke: C.accent, strokeWidth: 2 }));
    text(S, zx + zs / 2, zy + zs + 10, '100%', { size: 7, weight: 500, anchor: 'middle' });
    chip(S, PC, 242, 152);
    return S;
  },

  // C. Two-row pipeline: source → geometry on map → read classes → labels.
  C_pipeline() {
    const H = 132, S = mkSvg(W, H);
    const rows = [{ y: 6 }, { y: 72 }];
    // row 1
    let y0 = rows[0].y;
    docIcon(S, 6, y0 + 15, 38, 28, { lines: 3 });
    arrow(S, 50, y0 + 29, 70, y0 + 29);
    const m1 = landMap(S, 76, y0, 80, 58, { veil: 0.6 }); osmOutline(S, m1);
    arrow(S, 162, y0 + 29, 182, y0 + 29);
    // stacked share bar with threshold
    const bx = 188, bw = 120, by = y0 + 21, bh = 16;
    let x = bx;
    for (const [k, s] of SH) {
      const L = bw * s / 100, off = s < 10;
      S.add(el('rect', { x, y: by, width: L, height: bh, fill: C.white }));
      S.add(S.draw.rectangle(x, by, L, bh, { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7 }));
      text(S, x + L / 2, by + bh + 8, s + '%', { size: 6.5, anchor: 'middle', color: off ? C.muted : C.ink, weight: 500 });
      x += L;
    }
    text(S, bx + bw / 2, by - 7, 'keep ≥ 10%', { size: 7, anchor: 'middle', color: C.accent, weight: 600 });
    arrow(S, 314, y0 + 29, 334, y0 + 29);
    let cy = y0 + 29 - keep.length * 9.5 + 2;
    for (const [k] of keep) { chip(S, k, 340, cy); cy += 19; }
    // row 2
    y0 = rows[1].y;
    dashed(S, 4, y0 - 7, W - 4, y0 - 7, { color: C.panel, width: 1.4, dash: '0' });
    cameraIcon(S, 8, y0 + 17, 34, 24);
    arrow(S, 50, y0 + 29, 70, y0 + 29);
    const m2 = landMap(S, 76, y0, 80, 58, { grid: 8 });
    const c = m2.cell(...PHOTO); pixelBox(S, c); pin(S, c[0] + c[2] / 2, c[1] + c[3] / 2, 0.8);
    arrow(S, 162, y0 + 29, 182, y0 + 29);
    S.add(el('rect', { x: 188, y: y0 + 21, width: 16, height: 16, fill: C.white }));
    S.add(S.draw.rectangle(188, y0 + 21, 16, 16, { ...CLS[PC].o, stroke: C.accent, strokeWidth: 1.8 }));
    text(S, 210, y0 + 29.5, 'one pixel', { size: 7, color: C.accent, weight: 600 });
    arrow(S, 260, y0 + 29, 334, y0 + 29);
    chip(S, PC, 340, y0 + 22);
    return S;
  },

  // D. Big contrast: "polygon → many" vs "point → one", with a pie of shares.
  D_pie() {
    const H = 150, S = mkSvg(W, H);
    const m = landMap(S, 6, 8, 170, 134, { grid: 12 });
    const pts = osmOutline(S, m);
    const c = m.cell(...PHOTO); pixelBox(S, c);
    const px = c[0] + c[2] / 2, py = c[1] + c[3] / 2; pin(S, px, py);
    // pie for the polygon
    const R = 30, pcx = 238, pcy = 44;
    let a0 = -Math.PI / 2;
    for (const [k, s] of SH) {
      const a1 = a0 + 2 * Math.PI * s / 100;
      const arc = [[pcx, pcy]]; for (let t = 0; t <= 24; t++) { const a = a0 + (a1 - a0) * t / 24; arc.push([pcx + R * Math.cos(a), pcy + R * Math.sin(a)]); }
      S.add(el('polygon', { points: arc.map(p => p.join(',')).join(' '), fill: C.white }));
      S.add(S.draw.polygon(arc, { ...CLS[k].o, stroke: C.ink, strokeWidth: 0.7 }));
      a0 = a1;
    }
    S.add(S.draw.circle(pcx, pcy, 2 * R + 2, { stroke: C.accent, strokeWidth: 2 }));
    arrow(S, pts[1][0] + 4, pts[1][1] - 3, pcx - R - 6, pcy - 4, { color: C.accent, curve: [150, 10] });
    let y = 18;
    for (const [k, s] of keep) { chip(S, k, 290, y, { share: s }); y += 19; }
    for (const [k, s] of drop) { chip(S, k, 290, y, { share: s, off: true }); y += 19; }
    text(S, 290, y + 7, 'labels: share ≥ 10%', { size: 7, color: C.accent, weight: 600 });
    // single pixel
    const zx = 224, zy = 100, zs = 28;
    S.add(el('rect', { x: zx, y: zy, width: zs, height: zs, fill: C.white }));
    S.add(S.draw.rectangle(zx, zy, zs, zs, { ...CLS[PC].o, stroke: C.accent, strokeWidth: 2 }));
    arrow(S, px + 6, py + 4, zx - 6, zy + zs / 2, { color: C.accent, curve: [200, 112] });
    chip(S, PC, 290, zy + 6.5);
    text(S, 290, zy + 32, 'label: pixel class', { size: 7, color: C.accent, weight: 600 });
    return S;
  },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'B_two_panels';
