// Corpus pipeline: OpenStreetMap polygon to labelled sentences. Width 454 pt. Uses the helpers of ../lib.js.
const PW = 454;

// ---------- icons (each centred on cx, cy, ~s wide) ----------
const ic = {
  extracts(S, cx, cy, s = 30) {           // stack of map tiles
    for (let i = 2; i >= 0; i--) {
      const x = cx - s / 2 + i * 4 - 4, y = cy - s / 2 + 4 - i * 4 + 4;
      S.add(S.rc.rectangle(x, y, s - 8, s - 8, { fill: i ? C.white : C.panel, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.9, roughness: 0.8 }));
    }
    const x0 = cx - s / 2 - 4, y0 = cy - s / 2 + 8;
    S.add(S.rc.polygon([[x0 + 5, y0 + 6], [x0 + 13, y0 + 3], [x0 + 16, y0 + 10], [x0 + 8, y0 + 14]], { stroke: C.accent, strokeWidth: 1.1, roughness: 0.7 }));
    S.add(S.rc.polygon([[x0 + 14, y0 + 15], [x0 + 19, y0 + 13], [x0 + 20, y0 + 19], [x0 + 15, y0 + 19]], { stroke: C.accent, strokeWidth: 1.1, roughness: 0.6 }));
  },
  areas(S, cx, cy, s = 30) {               // closed polygon kept, open way dropped
    const h = s / 2;
    S.add(S.rc.polygon([[cx - h, cy - 2], [cx - h + 9, cy - h + 2], [cx + 1, cy - 4], [cx - 3, cy + h - 3], [cx - h + 2, cy + h - 4]], { fill: C.accent, fillStyle: 'hachure', hachureGap: 2.6, fillWeight: 0.5, stroke: C.accent, strokeWidth: 1.4, roughness: 0.8 }));
    S.add(S.rc.curve([[cx + 5, cy + h - 4], [cx + 9, cy - 3], [cx + 13, cy + 3], [cx + h + 2, cy - h + 3]], { stroke: C.muted, strokeWidth: 1, roughness: 0.6 }));
    S.add(S.rc.line(cx + 6, cy - h + 3, cx + h + 2, cy + h - 3, { stroke: C.ink, strokeWidth: 1, roughness: 0.5 }));
  },
  www(S, cx, cy, r = 9) {
    S.add(S.rc.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
    S.add(S.rc.ellipse(cx, cy, r, 2 * r, { stroke: C.accent, strokeWidth: 0.7, roughness: 0.5 }));
    S.add(S.rc.line(cx - r, cy, cx + r, cy, { stroke: C.accent, strokeWidth: 0.7, roughness: 0.4 }));
  },
  wiki(S, cx, cy, r = 9) {
    S.add(S.rc.circle(cx, cy, 2 * r, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
    S.add(el('text', { x: cx, y: cy + r * 0.42, 'text-anchor': 'middle', 'font-family': 'Kalam', 'font-weight': 600, 'font-size': r * 1.2, fill: C.ink }, 'W'));
  },
  tag(S, cx, cy, r = 9) {                  // OSM description tag
    const x = cx - r, y = cy - r * 0.7, w = 2 * r, h = 1.4 * r;
    S.add(S.rc.polygon([[x + 5, y], [x + w, y], [x + w, y + h], [x + 5, y + h], [x, y + h / 2]], { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
    S.add(el('circle', { cx: x + 5, cy: y + h / 2, r: 1.3, fill: C.accent }));
    S.add(S.rc.line(x + 9, y + h / 2 - 2, x + w - 3, y + h / 2 - 2, { stroke: C.muted, strokeWidth: 0.8, roughness: 0.4 }));
    S.add(S.rc.line(x + 9, y + h / 2 + 2, x + w - 6, y + h / 2 + 2, { stroke: C.muted, strokeWidth: 0.8, roughness: 0.4 }));
  },
  sources(S, cx, cy) {                     // three source icons stacked
    ic.www(S, cx, cy - 20, 8); ic.wiki(S, cx, cy, 8); ic.tag(S, cx, cy + 20, 8);
  },
  lang(S, cx, cy, s = 30) {                // speech bubble with language codes
    const x = cx - s / 2 - 2, y = cy - s / 2 + 2, w = s + 4, h = s - 8;
    S.add(S.rc.path(`M${x},${y} h${w} v${h} h${-w * 0.55} l-6,6 l1,-6 h${-w * 0.45 + 5} Z`, { stroke: C.ink, strokeWidth: 0.9, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
    text(S, cx, y + h * 0.33, 'fr  ja', { size: 6.5, weight: 600, color: C.accent, anchor: 'middle' });
    text(S, cx, y + h * 0.72, 'sw  de', { size: 6.5, weight: 600, color: C.accent, anchor: 'middle' });
  },
  split(S, cx, cy, s = 30) {               // page cut into sentence strips
    const x = cx - s / 2;
    for (let i = 0; i < 4; i++) {
      const y = cy - s / 2 + i * 8 + 1, w = [s, s - 6, s - 2, s - 12][i];
      S.add(S.rc.rectangle(x + (i % 2) * 2, y, w, 5.5, { stroke: C.ink, strokeWidth: 0.8, fill: i === 1 ? C.panel : C.white, fillStyle: 'solid', roughness: 0.6 }));
    }
  },
  relevance(S, cx, cy, s = 30) {           // sentence strips with ✓ / ✗ from two models
    const x = cx - s / 2;
    const rows = [[1, 1], [0, 0], [1, 0]];
    rows.forEach((r, i) => {
      const y = cy - 13 + i * 10;
      S.add(S.rc.rectangle(x - 2, y, s - 12, 6, { stroke: C.ink, strokeWidth: 0.8, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
      r.forEach((ok, k) => {
        const mx = x + s - 10 + k * 7, my = y + 3;
        if (ok) S.add(el('path', { d: `M${mx - 2.4},${my} l1.8,2 l3.2,-4.2`, stroke: C.accent, 'stroke-width': 1.3, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
        else S.add(el('path', { d: `M${mx - 2},${my - 2} l4,4 M${mx + 2},${my - 2} l-4,4`, stroke: C.muted, 'stroke-width': 1.1, fill: 'none', 'stroke-linecap': 'round' }));
      });
    });
  },
  enEmbed(S, cx, cy, s = 30) {             // EN chip + vector
    const x = cx - s / 2 - 2, y = cy - s / 2 + 2;
    S.add(S.rc.rectangle(x, y, 16, 12, { stroke: C.ink, strokeWidth: 0.9, fill: C.panel, fillStyle: 'solid', roughness: 0.6 }));
    text(S, x + 8, y + 6.3, 'EN', { size: 6.5, weight: 600, anchor: 'middle' });
    const shades = [C.accent, C.light, C.panel, C.accent, C.light, C.muted, C.panel, C.accent];
    shades.forEach((f, i) => {
      const vx = x + 21 + (i % 2) * 6, vy = y + Math.floor(i / 2) * 6.5;
      S.add(S.rc.rectangle(vx, vy, 5, 5, { stroke: C.ink, strokeWidth: 0.5, fill: f, fillStyle: 'solid', roughness: 0.4 }));
    });
  },
};

const STAGES = [
  ['extracts', 'OSM extracts'],
  ['areas', 'areas'],
  ['sources', 'text'],
  ['lang', 'language'],
  ['split', 'sentences'],
  ['relevance', 'relevance ×2'],
  ['enEmbed', 'EN + vectors'],
];
function stat(S, x, y, big, small, o = {}) {
  text(S, x, y, big, { size: o.size || 11, weight: 600, color: C.accent, anchor: o.anchor || 'middle' });
  text(S, x, y + (o.size || 11) * 0.95, small, { size: 6.8, color: C.muted, anchor: o.anchor || 'middle' });
}

const DESIGNS = {

  // A. One straight line of icon stations, numbers in and out.
  A_strip() {
    const H = 100, S = mkSvg(PW, H);
    const x0 = 30, step = (PW - 60) / 6, cy = 40;
    STAGES.forEach(([k, lab], i) => {
      const cx = x0 + i * step;
      S.add(S.rc.circle(cx, cy, 46, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.5 }));
      ic[k](S, cx, cy, 26);
      text(S, cx, cy + 32, lab, { size: 7, anchor: 'middle', weight: 500 });
      if (i < 6) arrow(S, cx + 25, cy, cx + step - 25, cy, { width: 0.9 });
    });
    stat(S, x0, 85, '846M', 'polygons');
    stat(S, x0 + 2 * step, 85, '2.62M', 'polygons');
    stat(S, x0 + 4 * step, 85, '98.4M', 'sentences');
    stat(S, x0 + 3 * step, 85, '88', 'languages');
    return S;
  },

  // B. Hourglass: polygons shrink, then text grows into sentences.
  B_hourglass() {
    const H = 140, S = mkSvg(PW, H);
    const cy = 72, L = 8, M = 200, R = PW - 8;
    // band: wide (846M) -> narrow (2.62M) -> wide (98.4M)
    const band = [[L, cy - 44], [M - 45, cy - 24], [M + 5, cy - 24], [R, cy - 40], [R, cy + 40], [M + 5, cy + 24], [M - 45, cy + 24], [L, cy + 44]];
    S.add(S.rc.polygon(band, { fill: C.panel, fillStyle: 'solid', stroke: C.light, strokeWidth: 0.9, roughness: 0.6 }));
    // stations along the band
    const xs = [34, 98, 175, 250, 310, 370, 428];
    STAGES.forEach(([k, lab], i) => {
      const cx = xs[i];
      if (k === 'sources') { ic.www(S, cx, cy - 15, 6.5); ic.wiki(S, cx, cy, 6.5); ic.tag(S, cx, cy + 15, 6.5); }
      else ic[k](S, cx, cy, 24);
      text(S, cx, cy + 56, lab, { size: 6.8, anchor: 'middle', color: C.ink, weight: 500 });
    });
    stat(S, 34, 10, '846M', 'polygons');
    stat(S, 175, 26, '2.62M', 'polygons');
    stat(S, 340, 10, '98.4M', 'sentences');
    stat(S, 250, 18, '88', 'languages');
    // flow ticks
    for (const x of [64, 136, 213, 281, 341, 400]) arrow(S, x - 6, cy, x + 6, cy, { color: C.muted, width: 0.8 });
    return S;
  },

  // C. Two rows: "find polygons" then "process text", U-turn.
  C_two_rows() {
    const H = 176, S = mkSvg(PW, H);
    const r1 = 44, r2 = 136;
    S.add(S.rc.rectangle(4, 4, PW - 8, 82, { fill: C.panel, fillStyle: 'solid', stroke: 'none', roughness: 0.5 }));
    text(S, 12, 14, 'OSM', { size: 7, weight: 600, color: C.accent });
    text(S, 12, 102, 'text', { size: 7, weight: 600, color: C.accent });
    ic.extracts(S, 56, r1, 28); text(S, 54, r1 + 26, 'OSM extracts', { size: 7, anchor: 'middle', weight: 500 });
    arrow(S, 86, r1, 160, r1); stat(S, 123, r1 - 19, '846M', 'polygons');
    ic.areas(S, 190, r1, 28); text(S, 190, r1 + 26, 'areas', { size: 7, anchor: 'middle', weight: 500 });
    arrow(S, 214, r1, 300, r1);
    ic.www(S, 326, r1 - 22, 8); ic.wiki(S, 326, r1, 8); ic.tag(S, 326, r1 + 22, 8);
    text(S, 345, r1 - 22, 'web', { size: 6.8, color: C.muted }); text(S, 345, r1, 'wiki', { size: 6.8, color: C.muted }); text(S, 345, r1 + 22, 'tags', { size: 6.8, color: C.muted });
    stat(S, 400, r1 - 6, '2.62M', 'polygons');
    arrow(S, 428, r1 + 22, 428, r2 - 18, { curve: [440, (r1 + r2) / 2] });
    const bot = [[404, 'lang', 'language'], [292, 'split', 'sentences'], [180, 'relevance', 'relevance ×2'], [68, 'enEmbed', 'EN + vectors']];
    const st = [['88', 'languages'], ['98.4M', 'sentences'], null];
    bot.forEach(([x, k, lab], i) => {
      ic[k](S, x, r2, 28);
      text(S, x, r2 + 26, lab, { size: 7, anchor: 'middle', weight: 500 });
      if (i < 3) {
        arrow(S, x - 26, r2, bot[i + 1][0] + 28, r2);
        if (st[i]) stat(S, (x + bot[i + 1][0]) / 2, r2 - 20, st[i][0], st[i][1]);
      }
    });
    return S;
  },

  // D. Worked example: one polygon flows to labelled sentences.
  D_example(N = { poly: '2.62M', sent: '98.4M', lfm: '33.0%', gemma: '35.9%' }) {
    const H = 132, S = mkSvg(PW, H), cy = 66;
    // 1. a single polygon on a tiny map
    S.add(S.rc.rectangle(6, cy - 30, 70, 60, { fill: C.panel, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.9 }));
    const pg = [[18, cy - 14], [46, cy - 22], [64, cy - 2], [50, cy + 20], [22, cy + 14]];
    S.add(S.rc.polygon(pg, { fill: C.accent, fillStyle: 'hachure', hachureGap: 3, fillWeight: 0.5, stroke: C.accent, strokeWidth: 2 }));
    S.add(S.rc.curve([[10, cy + 26], [36, cy + 22], [70, cy + 27]], { stroke: C.muted, strokeWidth: 1 }));
    // 2. three sources fan out
    const sy = [cy - 34, cy, cy + 34], sx = 120;
    ic.www(S, sx, sy[0], 9); ic.wiki(S, sx, sy[1], 9); ic.tag(S, sx, sy[2], 9);
    for (const y of sy) arrow(S, 80, cy, sx - 14, y, { width: 0.8, color: C.muted });
    // 3. documents with language
    const dx = 150;
    ['fr', 'ja', 'sw'].forEach((l, i) => {
      const y = sy[i] - 10;
      arrow(S, sx + 12, sy[i], dx - 3, sy[i], { width: 0.8, color: C.muted });
      docIcon(S, dx, y, 30, 20, { lines: 2 });
      S.add(S.rc.rectangle(dx + 20, y - 5, 15, 10, { fill: C.accent, fillStyle: 'solid', stroke: 'none', roughness: 0.4 }));
      text(S, dx + 27.5, y + 0.3, l, { size: 6.5, weight: 600, color: C.white, anchor: 'middle' });
    });
    // 4. sentences with two relevance ticks, EN, and a vector for the relevant ones
    const tx = 212;
    for (const y of sy) arrow(S, 184, y, tx - 4, cy - 30 + (y - sy[0]) * 0.6 + 10, { width: 0.8, color: C.muted });
    const marks = [[1, 1], [1, 0], [0, 0], [1, 1], [0, 0], [1, 1]];
    const c1 = tx + 110, c2 = tx + 136, ex = tx + 154, vx = ex + 18;
    marks.forEach((r, i) => {
      const y = cy - 33 + i * 11.5;
      const w = [92, 70, 84, 64, 80, 74][i];
      S.add(S.rc.rectangle(tx, y, w, 8, { stroke: C.ink, strokeWidth: 0.8, fill: C.white, fillStyle: 'solid', roughness: 0.6 }));
      S.add(S.rc.line(tx + 4, y + 4, tx + w - 6, y + 4, { stroke: C.muted, strokeWidth: 0.8, roughness: 0.3 }));
      r.forEach((ok, k) => {
        const mx = k ? c2 : c1, my = y + 4;
        if (ok) S.add(el('path', { d: `M${mx - 2.6},${my} l2,2.2 l3.4,-4.6`, stroke: C.accent, 'stroke-width': 1.4, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
        else S.add(el('path', { d: `M${mx - 2},${my - 2} l4,4 M${mx + 2},${my - 2} l-4,4`, stroke: C.muted, 'stroke-width': 1.1, fill: 'none', 'stroke-linecap': 'round' }));
      });
      S.add(S.rc.rectangle(ex, y, 13, 8, { stroke: C.ink, strokeWidth: 0.6, fill: C.panel, fillStyle: 'solid', roughness: 0.4 }));
      text(S, ex + 6.5, y + 4.3, 'EN', { size: 5.2, weight: 600, anchor: 'middle' });
      // only relevant sentences get a vector: LFM2.5 said yes (or failed and Gemma said yes, not drawn)
      if (r[0]) for (let j = 0; j < 5; j++) S.add(el('rect', { x: vx + j * 5.2, y: y + 1.2, width: 4.2, height: 5.6, fill: [C.accent, C.light, C.panel, C.muted, C.accent][(i + j) % 5], stroke: C.ink, 'stroke-width': 0.3 }));
    });
    const hy = cy - 44;
    text(S, c1, hy, 'LFM2.5', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
    text(S, c2, hy, 'Gemma', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
    text(S, ex + 6.5, hy, 'EN', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
    text(S, vx + 12.5, hy, 'vector', { size: 6.3, weight: 500, anchor: 'middle', color: C.muted });
    // stats
    const by = H - 16;
    stat(S, 41, by, N.poly, 'OSM polygons', { size: 10 });
    stat(S, tx + 46, by, N.sent, 'sentences', { size: 10 });
    text(S, c1, by, N.lfm, { size: 8, weight: 600, color: C.accent, anchor: 'middle' });
    text(S, c2, by, N.gemma, { size: 8, weight: 600, color: C.accent, anchor: 'middle' });
    text(S, (c1 + c2) / 2, by + 9.5, 'relevant', { size: 6.8, color: C.muted, anchor: 'middle' });
    return S;
  },
  // Same figure with the Corpus v4.0 dataset-card numbers (2,603,270 polygons, 99,887,086 sentences, 31.8% / 36.2%).
  D_example_v4() { return DESIGNS.D_example({ poly: '2.60M', sent: '99.9M', lfm: '31.8%', gemma: '36.2%' }); },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'D_example';
