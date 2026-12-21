// Render the diagrams to PDF and SVG (vector, Fira Sans embedded) with headless Chrome.
//
//   npm ci
//   node render.mjs corpus-pipeline            # its final design -> corpus-pipeline/figure.{pdf,svg}
//   node render.mjs assessment                 # its final designs -> assessment/<file>.{pdf,svg}
//   node render.mjs corpus-pipeline --all      # every design -> corpus-pipeline/out/<design>.{pdf,svg}
//
// CHROME=/path/to/chrome overrides the browser (default /usr/bin/google-chrome).
// Each page gets the Fira Sans font (base64), lib.js and <figure>/design.js, and the <figure>/*.jpg images as
// base64 in IMAGES (keyed by file name).
import { chromium } from 'playwright-core';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const here = path.dirname(fileURLToPath(import.meta.url));
const [figure, flag] = process.argv.slice(2);
if (!figure || !fs.existsSync(path.join(here, figure, 'design.js'))) {
  console.error('usage: node render.mjs <figure folder> [--all]');
  process.exit(2);
}
const read = (p) => fs.readFileSync(path.join(here, p), 'utf8');
// The weights and styles the drawings use.
const fira = (w, s) => fs.readFileSync(path.join(here, `node_modules/@fontsource/fira-sans/files/fira-sans-latin-${w}-${s}.woff2`)).toString('base64');
const fonts = [[400, 'normal'], [400, 'italic'], [500, 'normal'], [600, 'normal']]
  .map(([w, s]) => `@font-face{font-family:'Fira Sans';font-weight:${w};font-style:${s};src:url(data:font/woff2;base64,${fira(w, s)}) format('woff2')}`).join('');
const images = Object.fromEntries(fs.readdirSync(path.join(here, figure)).filter((f) => f.endsWith('.jpg'))
  .map((f) => [f, fs.readFileSync(path.join(here, figure, f)).toString('base64')]));
const page = `<!doctype html><html><head><meta charset="utf-8"><style>${fonts}
html,body{margin:0;padding:0;background:#fff} svg{display:block}</style>
<script>const IMAGES = ${JSON.stringify(images)};</script>
<script>${read('lib.js')}</script>
<script>${read(path.join(figure, 'design.js'))}</script></head><body></body></html>`;

const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome' });
// A fresh page per design: the scripts declare top-level constants.
async function open() {
  const p = await browser.newPage();
  p.on('pageerror', (e) => { console.error('page error:', e.message); process.exitCode = 1; });
  await p.setContent(page);
  await p.evaluate(async () => { for (const f of ['400', 'italic 400', '500', '600']) await document.fonts.load(`${f} 8px 'Fira Sans'`); });
  return p;
}
const first = await open();
const [names, final] = await first.evaluate(() => [Object.keys(DESIGNS), FINAL]);
await first.close();
// FINAL names one design (drawn as figure.*) or maps file names to designs, for a folder of several figures.
const finals = typeof final === 'string' ? [[final, 'figure']] : Object.entries(final).map(([file, n]) => [n, file]);
const jobs = flag === '--all' ? names.map((n) => [n, path.join(figure, 'out', n)]) : finals.map(([n, file]) => [n, path.join(figure, file)]);
for (const [name, base] of jobs) {
  const p = await open();
  const [w, h, svg] = await p.evaluate((n) => {
    const S = DESIGNS[n]();
    return [S.svg.viewBox.baseVal.width, S.svg.viewBox.baseVal.height, S.svg.outerHTML];
  }, name);
  const out = path.join(here, base);
  fs.mkdirSync(path.dirname(out), { recursive: true });
  fs.writeFileSync(`${out}.svg`, svg.replace(/(<svg[^>]*>)/, `$1<style>${fonts}</style>`) + "\n");
  await p.pdf({ path: `${out}.pdf`, width: `${w / 72}in`, height: `${h / 72 + 0.001}in`, printBackground: true,
    margin: { top: 0, bottom: 0, left: 0, right: 0 }, pageRanges: '1' });
  await p.close();
  console.log(`${name} -> ${path.relative(here, out)}.{pdf,svg} (${w} x ${h} pt)`);
}
await browser.close();
