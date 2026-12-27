// Draw the diagrams as PDF and SVG (vector, Fira Sans embedded) with headless Chrome, or check the committed ones.
//
//   npm ci
//   node render.mjs                      # every diagram -> <folder>/<file>.{pdf,svg}
//   node render.mjs corpus-pipeline      # the diagrams of one folder
//   node render.mjs --check              # draws nothing: fails when a committed file is not what the code draws
//
// CHROME=/path/to/chrome overrides the browser (default /usr/bin/google-chrome).
// Each page gets the Fira Sans font (base64), numbers.json in NUMBERS, the folder's data.json in DATA and its
// *.jpg images as base64 in IMAGES (keyed by file name), then lib.js and <folder>/design.js.
import { chromium } from 'playwright-core';
import { createHash } from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { sameDrawing } from './compare.mjs';

const here = path.dirname(fileURLToPath(import.meta.url));
const args = process.argv.slice(2);
const check = args.includes('--check');
const all = fs.readdirSync(here).filter((d) => fs.existsSync(path.join(here, d, 'design.js')));
const asked = args.filter((a) => a !== '--check');
const folders = asked.length ? asked : all;
if (!folders.every((d) => all.includes(d))) {
  console.error(`usage: node render.mjs [--check] [${all.join(' | ')}]`);
  process.exit(2);
}

const read = (...p) => fs.readFileSync(path.join(here, ...p), 'utf8');
// The weights and styles the drawings use.
const fira = (w, s) => fs.readFileSync(path.join(here, `node_modules/@fontsource/fira-sans/files/fira-sans-latin-${w}-${s}.woff2`)).toString('base64');
const fonts = [[400, 'normal'], [400, 'italic'], [500, 'normal'], [600, 'normal']]
  .map(([w, s]) => `@font-face{font-family:'Fira Sans';font-weight:${w};font-style:${s};src:url(data:font/woff2;base64,${fira(w, s)}) format('woff2')}`).join('');

function html(folder) {
  const images = Object.fromEntries(fs.readdirSync(path.join(here, folder)).filter((f) => f.endsWith('.jpg'))
    .map((f) => [f, fs.readFileSync(path.join(here, folder, f)).toString('base64')]));
  const data = fs.existsSync(path.join(here, folder, 'data.json')) ? read(folder, 'data.json') : 'null';
  return `<!doctype html><html><head><meta charset="utf-8"><style>${fonts}
html,body{margin:0;padding:0;background:#fff} svg{display:block}</style>
<script>const IMAGES = ${JSON.stringify(images)}, NUMBERS = ${read('numbers.json')}, DATA = ${data};</script>
<script>${read('lib.js')}</script>
<script>${read(folder, 'design.js')}</script></head><body></body></html>`;
}

// The PDF's title is the hash of the SVG drawn with it, so the check can tell a PDF left behind.
const titleOf = (svg) => createHash('sha256').update(svg).digest('hex');

// A PDF that Chrome wrote from another SVG does not hold that SVG's hash.
function outdated(base, svg) {
  const [oldSvg, oldPdf] = ['svg', 'pdf'].map((ext) => fs.existsSync(`${base}.${ext}`) && fs.readFileSync(`${base}.${ext}`));
  if (!oldSvg || !sameDrawing(oldSvg.toString(), svg)) return 'svg';
  return oldPdf && oldPdf.includes(titleOf(oldSvg.toString())) ? null : 'pdf';
}

const browser = await chromium.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome' });
let stale = 0;
for (const folder of folders) {
  const page = await browser.newPage();
  page.on('pageerror', (e) => { console.error(`${folder}: page error: ${e.message}`); process.exitCode = 1; });
  await page.setContent(html(folder));
  await page.evaluate(async () => { for (const f of ['400', 'italic 400', '500', '600']) await document.fonts.load(`${f} 8px 'Fira Sans'`); });
  for (const file of await page.evaluate(() => Object.keys(FIGURES))) {
    const [w, h, drawn] = await page.evaluate((name) => {
      document.body.replaceChildren();
      const { svg } = FIGURES[name]();
      return [svg.viewBox.baseVal.width, svg.viewBox.baseVal.height, svg.outerHTML];
    }, file);
    const svg = drawn.replace(/(<svg[^>]*>)/, `$1<style>${fonts}</style>`) + '\n';
    const base = path.join(here, folder, file);
    if (check) {
      const old = outdated(base, svg);
      if (old) { stale += 1; console.error(`${folder}/${file}.${old} is out of date`); }
      continue;
    }
    fs.writeFileSync(`${base}.svg`, svg);
    await page.evaluate((title) => { document.title = title; }, titleOf(svg));
    await page.pdf({ path: `${base}.pdf`, width: `${w / 72}in`, height: `${h / 72 + 0.001}in`, printBackground: true,
      margin: { top: 0, bottom: 0, left: 0, right: 0 }, pageRanges: '1' });
    console.log(`${folder}/${file}.{pdf,svg} (${w} x ${h} pt)`);
  }
  await page.close();
}
await browser.close();
if (stale) {
  console.error('Draw them again with: node render.mjs');
  process.exitCode = 1;
}
