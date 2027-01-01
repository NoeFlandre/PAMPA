// The world map of both explorers: a MapLibre dark basemap with deck.gl H3 hexagons on top. Runs as the
// `js_on_load` of a gr.HTML component (`element`, `props`, `trigger` and `watch` come from Gradio), followed by
// the app's own map.js, which calls `start` with what differs.
//
// `props.value` (JSON) carries the resolution and the filters of the cells, their PCA label, and the search,
// selection and comparison. The cells themselves are megabytes, so the script asks Python for them only when the
// resolution or the filters change: `download` gives one row per cell, [cell, count, PCA colour or null, ...,
// main source].
//
// The layer buttons colour the cells by density (log scale, additive blending: dense places glow), by PCA, by
// source or by a layer of the app. On top: a search's matches, the places that read like the selected one, or a
// comparison of two queries, each with a dot per cell so they show at world zoom; and the selected cell.
// "Places like this" triggers `similar`. The app triggers `pick` on a click and `zoom` on a zoom.
const { MapboxOverlay, H3HexagonLayer, ScatterplotLayer } = deck;
const RAMP = [
  [14, 30, 18],
  [28, 62, 30],
  [52, 98, 40],
  [94, 146, 56],
  [156, 207, 106],
  [238, 244, 196],
];
const MATCH = [232, 194, 90];
const ALIKE = [243, 235, 181];
const FIRST = [156, 207, 106];
const SECOND = [199, 125, 255];
const GLOW = { blend: true, blendColorOperation: "add", blendColorSrcFactor: "src-alpha", blendColorDstFactor: "one" };

const box = element.querySelector(".gx-map");
const OPENING_ZOOM = Number(box.dataset.zoom);
const map = new maplibregl.Map({
  container: box,
  style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center: [10, 28],
  zoom: OPENING_ZOOM,
  minZoom: 1,
  maxZoom: 9,
  attributionControl: { compact: true },
  renderWorldCopies: false,
  locale: { "Map.Title": "World map. Arrow keys move it, plus and minus zoom, Enter opens the place in the middle." },
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
const overlay = new MapboxOverlay({ interleaved: true, layers: [] });
map.addControl(overlay);

// What differs between the apps, given to `start`:
//   sources  each source's name and colour, by its key in the cells
//   unit     what a cell counts, in the singular
//   density  what more of it is called, in the legend
//   pca      the legend of the PCA layer, given the PCA label
//   tooFew   why the PCA layer is off
//   layers   the app's own layers, by name: `colour` of a cell given its alpha, `note` in its tooltip, `legend`
/** @type {App} */
let app;
let layer = "density";
/** @type {string | undefined} */
let labels;
let topCount = 1;
/** @type {CellRow[]} */
let cells = [];
/** @type {Partial<State>} */
let shown = {}; // the state on the map: `props.value`, once its cells are there

/** @type {(n: number) => number} */
const share = (n) => Math.min(1, Math.log1p(n) / Math.log1p(topCount));
/** @type {(hex: string) => Colour} */
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
/** @type {(cell: string) => Place} */
const center = (cell) => /** @type {Place} */ (h3.cellToLatLng(cell).reverse());

/** @type {(n: number) => Colour} */
function ramp(n) {
  const x = share(n) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  return RAMP[i].map((a, j) => Math.round(a + (RAMP[i + 1][j] - a) * (x - i)));
}

/** @type {(d: CellRow) => Colour} */
function colour(d) {
  const alpha = Math.round(110 + 145 * share(d[1]));
  if (layer === "pca") return d[2] ? [...rgb(d[2]), 235] : [0, 0, 0, 0];
  if (layer === "source") return [...app.sources[/** @type {string} */ (d.at(-1))][1], alpha];
  if (app.layers[layer]) return app.layers[layer].colour(d, alpha);
  return [...ramp(d[1]), alpha];
}

// The last maps asked for, as promises of their cells: going back to one downloads nothing.
const MAPS_KEPT = 6;
/** @type {Map<string, Promise<CellRow[]>>} */
const maps = new Map();

// One row per cell, from the columns that `Explorer.cells` packs: a cell is a step from the one before it.
/** @type {(resolution: number, filters: unknown) => Promise<CellRow[]>} */
async function download(resolution, filters) {
  const answer = await fetch(
    `gradio_api/cells?${new URLSearchParams({ resolution: String(resolution), filters: JSON.stringify(filters) })}`,
  );
  if (!answer.ok) throw new Error(`The map's cells: ${answer.status}`);
  /** @type {[number[], ...any[][]]} */
  const [steps, ...columns] = await answer.json();
  const prefix = `8${resolution}`;
  const size = 8 ** (15 - resolution);
  let at = 0;
  return steps.map((step, i) => {
    at += step;
    const cell = prefix + ((at + 1) * size - 1).toString(16).padStart(13, "0");
    return /** @type {CellRow} */ ([cell, ...columns.map((column) => column[i])]);
  });
}

/** @type {(asked: Asked) => Promise<CellRow[]>} */
function cellsOf({ resolution, filters }) {
  const key = JSON.stringify([resolution, filters]);
  const rows = maps.get(key) ?? download(resolution, filters);
  maps.delete(key);
  maps.set(key, rows); // the last one used is the last to go
  if (maps.size > MAPS_KEPT) maps.delete(/** @type {string} */ (maps.keys().next().value));
  rows.catch(() => maps.delete(key)); // the next event asks again
  return rows;
}

// Draws the new state once its cells are there, unless a newer state came meanwhile. Sets the colour scale's top
// (the 99th percentile of the counts). A layer button only re-renders the state it already has.
let latest = 0;
async function refresh() {
  const mine = ++latest;
  const next = JSON.parse(props.value);
  const rows = await cellsOf(next);
  if (mine !== latest) return;
  shown = next;
  if (rows !== cells) {
    cells = rows;
    const sorted = cells.map((d) => d[1]).sort((a, b) => a - b);
    topCount = sorted[Math.floor(sorted.length * 0.99)] || 1;
  }
  render();
  focus();
}

/** @type {Parameters<deck.MapboxOverlay["setProps"]>[0]["getTooltip"]} */
function tooltip({ object, layer: under }) {
  if (!object || !under) return null;
  /** @type {(v: number, unit: string) => string} */
  const n = (v, unit) => `${v.toLocaleString()} ${unit}${v === 1 ? "" : "s"}`;
  if (under.id === "cells") {
    const note =
      layer === "source"
        ? `mostly ${app.sources[/** @type {string} */ (object.at(-1))][0]}`
        : app.layers[layer]?.note(object);
    return { text: n(object[1], app.unit) + (note ? ` · ${note}` : ""), className: "gx-tooltip" };
  }
  if (under.id.startsWith("matches")) return { text: n(object[1], "match"), className: "gx-tooltip" };
  return null;
}

// One overlay: hexagons, and a glowing dot on each so they show at world zoom.
/** @type {(id: string, data: Match[], fill: (d: Match) => Colour, radius: number | ((d: Match) => number)) => deck.Layer[]} */
function overlayLayers(id, data, fill, radius) {
  return [
    new H3HexagonLayer({
      id,
      data,
      beforeId: labels,
      getHexagon: (d) => d[0],
      getFillColor: fill,
      stroked: true,
      getLineColor: [255, 255, 255, 120],
      lineWidthMinPixels: 1,
      extruded: false,
      pickable: true,
      parameters: GLOW,
    }),
    new ScatterplotLayer({
      id: `${id}-dots`,
      data,
      getPosition: (d) => center(d[0]),
      getRadius: radius,
      radiusUnits: "pixels",
      getFillColor: fill,
      stroked: true,
      getLineColor: [255, 255, 255, 200],
      lineWidthMinPixels: 1,
      pickable: true,
      parameters: GLOW,
    }),
  ];
}

// PCA is offered when the filters keep two places to colour; otherwise its button is off and the map shows density.
function offerPca() {
  const off = !cells.some((d) => d[2]);
  const button = element.querySelector('.gx-layers button[data-layer="pca"]');
  button.disabled = off;
  button.title = off ? app.tooFew : "";
  if (off && layer === "pca") switchLayer("density");
}

/** @type {(name: string) => void} */
function switchLayer(name) {
  layer = name;
  element.querySelectorAll(".gx-layers button").forEach((b) => {
    b.ariaPressed = String(b.dataset.layer === name);
  });
}

function render() {
  offerPca();
  const { matches = [], similar = [], compare = [], selected } = shown;
  const busy = matches.length + similar.length + compare.length > 0;
  const most = matches.reduce((m, d) => Math.max(m, d[1]), 1);
  const widest = compare.reduce((m, d) => Math.max(m, Math.abs(d[1])), 1e-6);
  /** @type {(d: Match) => Colour} */
  const lean = (d) => [...(d[1] >= 0 ? FIRST : SECOND), Math.round(80 + (175 * Math.abs(d[1])) / widest)];
  overlay.setProps({
    getTooltip: tooltip,
    layers: [
      new H3HexagonLayer({
        id: "cells",
        data: cells,
        beforeId: labels,
        getHexagon: (d) => d[0],
        getFillColor: colour,
        stroked: false,
        extruded: false,
        pickable: true,
        opacity: busy ? 0.25 : 0.9,
        parameters: layer === "density" ? GLOW : {},
        updateTriggers: { getFillColor: layer },
      }),
      ...overlayLayers(
        "matches",
        matches,
        (d) => [...MATCH, Math.round(110 + 145 * Math.sqrt(d[1] / most))],
        (d) => 3 + 7 * Math.sqrt(d[1] / most),
      ),
      ...overlayLayers("similar", similar, (d) => [...ALIKE, Math.round(60 + 195 * Math.max(0, d[1]))], 5),
      ...overlayLayers("compare", compare, lean, (d) => 3 + (6 * Math.abs(d[1])) / widest),
      new H3HexagonLayer({
        id: "selected",
        data: selected ? [[selected]] : [],
        getHexagon: (d) => d[0],
        filled: false,
        stroked: true,
        extruded: false,
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 2.5,
      }),
    ],
  });
  element.querySelector(".gx-alike").hidden = !selected || compare.length > 0;
  legend(matches.length > 0, similar.length > 0, compare.length > 0, shown.pca_label);
}

/** @type {(fill: Colour, text: string, round?: boolean) => string} */
function swatch(fill, text, round) {
  return (
    `<span class="gx-swatch${round ? " gx-round" : ""}" style="background: rgb(${fill.join(",")})"></span>` +
    `<span>${text}</span>`
  );
}

/** @type {(matches: boolean, similar: boolean, compare: boolean, pcaLabel?: string) => void} */
function legend(matches, similar, compare, pcaLabel) {
  /** @type {Record<string, string>} */
  const parts = {
    density: `<span class="gx-ramp"></span><span>fewer → more ${app.density}</span>`,
    pca: `<span>${app.pca(pcaLabel)}</span>`,
    source: Object.values(app.sources)
      .map(([text, fill]) => swatch(fill, text))
      .join(""),
  };
  let html = parts[layer] ?? app.layers[layer].legend();
  if (matches) html += swatch(MATCH, "search matches", true);
  if (similar) html += swatch(ALIKE, "places alike", true);
  if (compare) html += swatch(FIRST, "first query", true) + swatch(SECOND, "second query", true);
  element.querySelector(".gx-legend").innerHTML = html;
}

// Moves to a surprise place, or to the matches of a new search when the visitor would see none of them.
function focus() {
  const { focus: move, selected, matches = [], compare = [] } = shown;
  if (!move) return;
  if (selected) map.flyTo({ center: center(selected), zoom: Math.max(map.getZoom(), 5), speed: 1.4 });
  else showMatches([...matches, ...compare].map((d) => center(d[0])));
}

// Zooms out over the first match, unless a match is in view already.
/** @type {(places: Place[]) => void} */
function showMatches(places) {
  const view = map.getBounds();
  if (!places.length || places.some((place) => view.contains(place))) return;
  map.flyTo({ center: places[0], zoom: Math.min(map.getZoom(), OPENING_ZOOM), speed: 1.4 });
}

element.querySelectorAll(".gx-layers button").forEach((button) => {
  button.addEventListener("click", () => {
    if (button.disabled) return;
    switchLayer(button.dataset.layer);
    render();
  });
});
element.querySelector(".gx-alike").addEventListener("click", () => trigger("similar", { cell: shown.selected }));

// A click picks the glowing dot under it (a match, a place alike or a compared place): at world zoom the dot is much
// bigger than its cell. Else it picks the cell at its coordinates, without deck.gl: deck.gl picks on the press and
// drops the click when that takes longer than a tap, as on a slow phone or over a few hundred thousand cells.
const DOTS = ["matches-dots", "similar-dots", "compare-dots"];
/** @type {(click: maplibregl.Click, reach: number) => boolean} */
function openPlace({ lngLat, point }, reach) {
  if (!cells.length) return false;
  const dot = overlay.pickObject({ x: point.x, y: point.y, radius: 2, layerIds: DOTS });
  const cell = dot?.object[0] ?? nearest(h3.latLngToCell(lngLat.lat, lngLat.lng, h3.getResolution(cells[0][0])), reach);
  if (cell) trigger("pick", { cell });
  return Boolean(cell);
}
map.on("click", (click) => openPlace(click, 0));

// The cell of the map closest to `cell`, at most `reach` cells away.
/** @type {(cell: string, reach: number) => string | undefined} */
function nearest(cell, reach) {
  if (!reach) return cells.some((d) => d[0] === cell) ? cell : undefined; // a click: no need to index every cell
  const known = new Set(cells.map((d) => d[0]));
  for (let steps = 0; steps <= reach; steps++) {
    const found = h3.gridDisk(cell, steps).find((near) => known.has(near));
    if (found) return found;
  }
  return undefined;
}

// The keyboard has no pointer: Enter opens the place nearest to the middle of the map.
const REACH = 10;
const said = element.querySelector(".gx-said");
map.getCanvas().addEventListener("keydown", ({ key }) => {
  const lngLat = map.getCenter();
  if (key === "Enter" && !openPlace({ lngLat, point: map.project(lngLat) }, REACH)) {
    said.textContent = "No place near the middle of the map. Move it with the arrow keys.";
  }
});

// Screen readers say what the reading panel starts with, each time it changes.
/** @type {(panel: Element) => void} */
function sayChanges(panel) {
  new MutationObserver(() => {
    const parts = panel.querySelector(".gx-head")?.children ?? panel.querySelectorAll(".gx-empty");
    said.textContent = Array.from(parts, (part) => part.textContent).join(". ");
  }).observe(panel, { childList: true, subtree: true });
}

// Draws the map for `differences` (see `app`), once it has loaded and at every new state.
/** @type {(differences: Omit<App, "layers"> & Partial<App>) => void} */
// biome-ignore lint/correctness/noUnusedVariables: the app's own map.js calls it
function start(differences) {
  app = { layers: {}, ...differences };
  cellsOf(JSON.parse(props.value)); // they download while the basemap loads
  map.on("load", () => {
    labels = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
    refresh();
    watch("value", refresh);
    sayChanges(/** @type {Element} */ (document.querySelector("#gx-panel")));
  });
}
