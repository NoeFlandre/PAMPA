// One real place: its OpenStreetMap polygon, a corpus sentence, a geotagged photo taken inside it with its two
// captions, and the EUNIS / WorldCover labels of both. Width 454 pt. Uses the helpers of ../lib.js; the photo is
// photo.jpg (render.mjs passes it as IMAGES['photo.jpg']). Every value below was read from the published datasets
// (see README.md): Corpus v4.0 (polygon, shape, sentence, labels), geotagged photos v3.0 (photo, captions),
// Corpus-Assessment v1.3 (labels of the pixel under the photo).
const DATA = {"place":"Naturschutzgebiet Süderlügumer Binnendünen","region":"Schleswig-Holstein, Germany","polygon_id":"way/330756627","osm_tag":"leisure=nature_reserve","area_km2":0.41,
"rings":[[[8.9235652,54.8702908],[8.9242965,54.8701015],[8.9262608,54.8695658],[8.9270166,54.869391],[8.9277527,54.8692635],[8.9293559,54.8689858],[8.9305782,54.8687659],[8.9311739,54.868664],[8.9317255,54.8685718],[8.9319635,54.8689731],[8.9322551,54.8694647],[8.9326245,54.8701126],[8.9318556,54.8703326],[8.9307211,54.8710865],[8.9311409,54.8715045],[8.9317056,54.8715407],[8.9317794,54.8716665],[8.9326208,54.8715367],[8.9328967,54.8719052],[8.9336018,54.8717573],[8.9342078,54.8726919],[8.9342971,54.8728896],[8.9348293,54.8737298],[8.9358817,54.8753414],[8.9361153,54.8757203],[8.9326197,54.8758332],[8.9304092,54.8759258],[8.9281967,54.8760259],[8.9280881,54.8760031],[8.9280029,54.8759632],[8.9278504,54.875828],[8.9273928,54.8754072],[8.9271561,54.8751993],[8.9269624,54.8750555],[8.9267763,54.8749522],[8.9265474,54.8748526],[8.9258429,54.8745872],[8.9241018,54.8711492],[8.9235652,54.8702908]]],
"photo":{"id":"wikimedia/05da6bea8a9e743a","lat":54.8722,"lon":8.92917,"license":"CC BY-SA 4.0","taken":"2018-05-11","file":"Schleswig-Holstein, Süderlügum, Naturschutzgebiet Süderlügumer Binnendünen NIK 2082.jpg"},
"sentence":{"id":"cf031fdc568c1f4075af86b5f7ecba4d","lang":"deu_Latn","source":"wikipedia","text":"Die Heiden werden in erster Linie von Besenheide und Krähenbeere gebildet.","text_en":"The heaths are primarily made up of broom heath and crowberry.","lfm25":"yes","gemma4":"yes"},
"labels":{"polygon":{"eunis":["S42 Dry heath",0.837],"worldcover":["Grassland",0.9]},
"photo":{"eunis":"S42 Dry heath","worldcover":"Grassland"}}};

const TW = 454;

const GEMMA_X = '"… wide stretches of light tan, sandy bare soil … alongside patches of low, rugged vegetation …"';
const LFM_X = '"… a coastal or dune environment, characterized by a combination of sandy soils and sparse vegetation …"';

// word-wrap a string into lines no wider than w (measured in the page)
function wrap(S, s, w, o = {}) {
  const words = s.split(' '), lines = []; let cur = '';
  const meas = (t) => { const n = text1(S, 0, -50, t, o); const L = n.getComputedTextLength(); n.remove(); return L; };
  for (const wd of words) { const t = cur ? cur + ' ' + wd : wd; if (meas(t) > w && cur) { lines.push(cur); cur = wd; } else cur = t; }
  if (cur) lines.push(cur);
  return lines;
}
function para(S, x, y, s, w, o = {}) {
  const lh = o.lh || (o.size || 7) * 1.25, ls = wrap(S, s, w, o);
  ls.forEach((l, i) => text1(S, x, y + i * lh, l, o));
  return ls.length * lh;
}
function tickMark(S, mx, my, s = 1, col = C.accent) {
  S.add(el('path', { d: `M${mx - 2.6 * s},${my} l${2 * s},${2.2 * s} l${3.4 * s},${-4.6 * s}`, stroke: col, 'stroke-width': 1.4, fill: 'none', 'stroke-linecap': 'round', 'stroke-linejoin': 'round' }));
}
// small filled chip with white text (model names)
function tag(S, x, y, s, o = {}) {
  const t = text1(S, 0, -50, s, { size: o.size || 6, weight: 600 }); const w = t.getComputedTextLength() + 8; t.remove();
  S.add(S.draw.rectangle(x, y - 5, w, 10, { fill: o.fill || C.accent, fillStyle: 'solid', stroke: 'none' }));
  text1(S, x + w / 2, y + 0.3, s, { size: o.size || 6, weight: 600, color: C.white, anchor: 'middle' });
  return w;
}

// The real OSM polygon (lon/lat rings) drawn into box (x, y, w, h), with the photo pin. Returns pin position.
function placeMap(S, x, y, w, h) {
  const all = DATA.rings.flat();
  const lat0 = all.reduce((a, p) => a + p[1], 0) / all.length, k = Math.cos(lat0 * Math.PI / 180);
  const xs = all.map(p => p[0] * k), ys = all.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const pad = 0.1, sc = Math.min(w / ((x1 - x0) * (1 + 2 * pad)), h / ((y1 - y0) * (1 + 2 * pad)));
  const cx = x + w / 2, cy = y + h / 2, mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
  const P = (lon, lat) => [cx + (lon * k - mx) * sc, cy - (lat - my) * sc];
  // paper + faint heath tint inside the polygon
  S.add(S.draw.rectangle(x, y, w, h, { fill: C.panel, fillStyle: 'solid', stroke: 'none' }));
  for (const r of DATA.rings) {
    const pts = r.map(p => P(p[0], p[1]));
    S.add(el('polygon', { points: pts.map(p => p.join(',')).join(' '), fill: C.white }));
    S.add(S.draw.polygon(pts, { fill: C.light, fillStyle: 'tint', stroke: C.accent, strokeWidth: 1.8 }));
  }
  // scale bar: 200 m
  const m200 = 200 / 111320 * sc; // degrees of latitude per 200 m, times scale
  const sbx = x + 6, sby = y + h - 7;
  S.add(S.draw.line(sbx, sby, sbx + m200, sby, { stroke: C.ink, strokeWidth: 1 }));
  for (const t of [sbx, sbx + m200]) S.add(S.draw.line(t, sby - 2, t, sby + 2, { stroke: C.ink, strokeWidth: 0.8 }));
  text1(S, sbx + m200 + 4, sby, '200 m', { size: 6, color: C.muted });
  // north arrow
  const nx = x + w - 9, ny = y + 9;
  S.add(el('path', { d: `M${nx},${ny - 5} L${nx + 2.6},${ny + 3} L${nx},${ny + 1.5} L${nx - 2.6},${ny + 3} Z`, fill: C.ink }));
  text1(S, nx, ny + 9, 'N', { size: 5.5, anchor: 'middle', color: C.muted, weight: 600 });
  const [px, py] = P(DATA.photo.lon, DATA.photo.lat);
  pin(S, px, py, 0.9);
  return [px, py];
}

function photoBox(S, x, y, w) {
  const h = w * 533 / 800;
  S.add(el('image', { href: 'data:image/jpeg;base64,' + IMAGES['photo.jpg'], x, y, width: w, height: h, preserveAspectRatio: 'xMidYMid slice' }));
  S.add(S.draw.rectangle(x, y, w, h, { stroke: C.ink, strokeWidth: 1.1 }));
  return h;
}

// one label row: scheme | polygon chip (share) | tick | photo chip
function labelRow(S, x, y, scheme, poly, share, photo, o = {}) {
  const cw = o.cw || 92, h = 13;
  text1(S, x, y + h / 2 + 0.3, scheme, { size: 6.8, weight: 600, color: C.muted });
  const ax = x + (o.lw || 44);
  for (const [bx, lab] of [[ax, poly + `  ${Math.round(share * 100)}%`], [ax + cw + 18, photo]]) {
    S.add(S.draw.rectangle(bx, y, cw, h, { fill: C.panel, fillStyle: 'solid', stroke: C.ink, strokeWidth: 0.8 }));
    text1(S, bx + cw / 2, y + h / 2 + 0.3, lab, { size: 6.8, weight: 500, anchor: 'middle' });
  }
  S.add(el('text', { x: ax + cw + 9, y: y + h / 2 + 0.3, 'font-family': FONT, 'font-size': 9, 'font-weight': 600, fill: C.accent, 'text-anchor': 'middle', 'dominant-baseline': 'middle' }, '='));
  return h;
}

function sentenceCard(S, x, y, w) {
  const s = DATA.sentence;
  docIcon(S, x, y, 20, 15, { lines: 2 });
  text1(S, x + 26, y + 4, 'Wikipedia (de)', { size: 6.6, weight: 600, color: C.muted });
  let tx = x + 26, ty = y + 14;
  tx += tag(S, tx, ty, 'LFM2.5: relevant') + 4; tag(S, tx, ty, 'Gemma: relevant');
  let yy = y + 26;
  yy += para(S, x, yy, '"' + s.text + '"', w, { size: 7.6, weight: 500 });
  yy += 1;
  yy += para(S, x, yy, '"' + s.text_en + '"', w, { size: 7, color: C.muted, italic: true });
  return yy - y;
}

function captions(S, x, y, w) {
  let yy = y;
  for (const [name, ex] of [['Gemma 4', GEMMA_X], ['LFM3-VL', LFM_X]]) {
    tag(S, x, yy + 1, name);
    yy += 11;
    yy += para(S, x, yy, ex, w, { size: 6.8, lh: 8.2 }) + 4;
  }
  return yy - y;
}

const DESIGNS = {
  // A. Map on the left; sentence top right, photo + captions middle, labels bottom.
  A_map_left() {
    const H = 208, S = mkSvg(TW, H);
    // header (map column only)
    text1(S, 6, 8, 'Süderlügumer Binnendünen', { size: 8.4, weight: 600 });
    text1(S, 6, 18, 'nature reserve, Schleswig-Holstein, Germany', { size: 6.3, color: C.muted });
    text1(S, 6, 26.5, `OSM ${DATA.polygon_id} · ${DATA.area_km2} km²`, { size: 6.3, color: C.muted });
    const [px, py] = placeMap(S, 6, 34, 140, 140);
    text1(S, 76, 183, 'OpenStreetMap polygon and photo location', { size: 6.2, color: C.muted, anchor: 'middle' });
    // sentence
    const sx = 162, sw = TW - sx - 6;
    sentenceCard(S, sx, 4, sw);
    dashed(S, 146, 52, sx - 4, 24, { color: C.accent, width: 1 });
    // photo + captions
    const py0 = 60, pw = 112;
    const ph = photoBox(S, sx, py0, pw);
    text1(S, sx, py0 + ph + 6, 'Photo: Nightflyer, Wikimedia Commons, CC BY-SA 4.0', { size: 5.6, color: C.muted });
    dashed(S, px + 4, py - 9, sx - 4, py0 + ph / 2, { color: C.accent, width: 1 });
    captions(S, sx + pw + 10, py0 + 2, TW - (sx + pw + 10) - 6);
    // labels
    const ly = 162;
    text1(S, sx + 44 + 46, ly, 'polygon (largest share)', { size: 6.2, color: C.muted, anchor: 'middle' });
    text1(S, sx + 44 + 110 + 46, ly, 'photo (pixel)', { size: 6.2, color: C.muted, anchor: 'middle' });
    labelRow(S, sx, ly + 5, 'EUNIS', 'S42 Dry heath', DATA.labels.polygon.eunis[1], 'S42 Dry heath');
    labelRow(S, sx, ly + 23, 'WorldCover', 'Grassland', DATA.labels.polygon.worldcover[1], 'Grassland');
    return S;
  },

  // B. Three columns: text | place | photo, labels under the map.
  B_three_columns() {
    const H = 204, S = mkSvg(TW, H);
    const c1 = 6, c1w = 136, c2 = 158, c2w = 138, c3 = 312, c3w = TW - 312 - 6;
    // column heads
    text1(S, c1, 8, 'text', { size: 7.4, weight: 600, color: C.accent });
    text1(S, c2, 8, 'place', { size: 7.4, weight: 600, color: C.accent });
    text1(S, c3, 8, 'photo', { size: 7.4, weight: 600, color: C.accent });
    // text
    sentenceCard(S, c1, 16, c1w);
    // place
    text1(S, c2 + c2w / 2, 19, 'NSG Süderlügumer Binnendünen', { size: 7, weight: 600, anchor: 'middle' });
    text1(S, c2 + c2w / 2, 28, `OSM ${DATA.polygon_id} · ${DATA.area_km2} km²`, { size: 6, color: C.muted, anchor: 'middle' });
    const [px, py] = placeMap(S, c2 + 14, 34, c2w - 28, 104);
    dashed(S, c1 + c1w + 2, 60, c2 + 12, 70, { color: C.accent, width: 1 });
    // photo
    const ph = photoBox(S, c3, 16, c3w);
    text1(S, c3 + c3w, 16 + ph + 6, 'Photo: Nightflyer, Wikimedia Commons, CC BY-SA 4.0', { size: 5.6, color: C.muted, anchor: 'end' });
    dashed(S, px + 4, py - 9, c3 - 3, 16 + ph / 2, { color: C.accent, width: 1 });
    captions(S, c3, 16 + ph + 16, c3w);
    // labels under text + map
    const lx = 24, ly = 152;
    text1(S, lx + 44 + 46, ly, 'polygon (largest share)', { size: 6.2, color: C.muted, anchor: 'middle' });
    text1(S, lx + 44 + 110 + 46, ly, 'photo (pixel)', { size: 6.2, color: C.muted, anchor: 'middle' });
    labelRow(S, lx, ly + 5, 'EUNIS', 'S42 Dry heath', DATA.labels.polygon.eunis[1], 'S42 Dry heath');
    labelRow(S, lx, ly + 23, 'WorldCover', 'Grassland', DATA.labels.polygon.worldcover[1], 'Grassland');
    return S;
  },
};

// The design used in the published figure; render.mjs writes it as figure.pdf / .svg / .png.
const FINAL = 'A_map_left';
