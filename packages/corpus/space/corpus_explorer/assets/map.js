// The world map: a MapLibre dark basemap with deck.gl H3 hexagons on top. Runs as the `js_on_load` of a
// gr.HTML component (`element`, `props`, `trigger` and `watch` come from Gradio). `props.names` gives the
// languages with a colour of their own. `props.value` (JSON) carries the cells of the layers the filters keep,
// one row per cell: [cell, sentences, PCA colour or null, most frequent language, main source]; the PCA
// label; and the search, selection and comparison.
//
// The layer buttons colour the cells by sentence density (log scale, additive blending: dense places glow),
// by PCA, by language or by source. On top, from `props.value` (JSON): a search's matches, the places that
// read like the selected one, or a comparison of two queries, each with a dot per cell so they show at world
// zoom; and the selected cell. Clicking a cell triggers `pick`; "Places like this" triggers `similar`.
const { MapboxOverlay, H3HexagonLayer, ScatterplotLayer } = deck;
const RAMP = [[14, 30, 18], [28, 62, 30], [52, 98, 40], [94, 146, 56], [156, 207, 106], [238, 244, 196]];
const MATCH = [232, 194, 90];
const ALIKE = [243, 235, 181];
const FIRST = [156, 207, 106];
const SECOND = [232, 194, 90];
const SOURCES = {
  website: ["Website", [255, 176, 0]],
  osm_description: ["OSM description", [126, 231, 135]],
  wikipedia: ["Wikipedia", [121, 192, 255]],
  wikivoyage: ["Wikivoyage", [210, 168, 255]],
};
const PALETTE = [
  [255, 107, 107], [255, 217, 61], [107, 203, 119], [77, 150, 255], [199, 125, 255],
  [255, 159, 28], [46, 196, 182], [241, 91, 181], [160, 196, 255], [230, 230, 230],
];
const OTHER = [90, 98, 114];
const GLOW = { blend: true, blendColorOperation: "add", blendColorSrcFactor: "src-alpha", blendColorDstFactor: "one" };

const OPENING_ZOOM = 1.4;
const map = new maplibregl.Map({
  container: element.querySelector(".gx-map"),
  style: "https://basemaps.cartocdn.com/gl/dark-matter-gl-style/style.json",
  center: [10, 28], zoom: OPENING_ZOOM, minZoom: 1, maxZoom: 9,
  attributionControl: { compact: true }, renderWorldCopies: false,
});
map.addControl(new maplibregl.NavigationControl({ showCompass: false }), "bottom-right");
const overlay = new MapboxOverlay({ interleaved: true, layers: [] });
map.addControl(overlay);

const names = props.names || {};
const languages = Object.keys(names);
let layer = "density";
let labels;
let top = 1;
let cells = [];
let shown = {};  // the map's state: `props.value`, parsed once per redraw

const share = (n) => Math.min(1, Math.log1p(n) / Math.log1p(top));
const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
const center = (cell) => h3.cellToLatLng(cell).reverse();

function ramp(n) {
  const x = share(n) * (RAMP.length - 1);
  const i = Math.min(RAMP.length - 2, Math.floor(x));
  return RAMP[i].map((a, j) => Math.round(a + (RAMP[i + 1][j] - a) * (x - i)));
}

function colour(d) {
  const alpha = Math.round(110 + 145 * share(d[1]));
  if (layer === "pca") return d[2] ? [...rgb(d[2]), 235] : [0, 0, 0, 0];
  if (layer === "language") return [...(PALETTE[languages.indexOf(d[3])] || OTHER), alpha];
  if (layer === "source") return [...SOURCES[d[4]][1], alpha];
  return [...ramp(d[1]), alpha];
}

// The new state, its cells (the layers the filters keep), and the colour scale's top (the 99th percentile of
// their counts). A layer button only re-renders the state it already has.
function refreshState() {
  try { shown = JSON.parse(props.value || "{}"); } catch { shown = {}; }
  cells = shown.cells || [];
  const sorted = cells.map((d) => d[1]).sort((a, b) => a - b);
  top = sorted[Math.floor(sorted.length * 0.99)] || 1;
}

function tooltip({ object, layer: shown }) {
  if (!object || !shown) return null;
  const n = (v, unit) => `${v.toLocaleString()} ${unit}${v === 1 ? "" : "s"}`;
  if (shown.id === "cells") {
    const extra = layer === "language" ? ` · ${names[object[3]] || object[3]}`
      : layer === "source" ? ` · mostly ${SOURCES[object[4]][0]}` : "";
    return { text: n(object[1], "relevant sentence") + extra, className: "gx-tooltip" };
  }
  if (shown.id.startsWith("matches")) return { text: n(object[1], "match"), className: "gx-tooltip" };
  return null;
}

// One overlay: hexagons, and a glowing dot on each so they show at world zoom.
function overlayLayers(id, data, fill, radius) {
  return [
    new H3HexagonLayer({
      id, data, beforeId: labels, getHexagon: (d) => d[0], getFillColor: fill, stroked: true,
      getLineColor: [255, 255, 255, 120], lineWidthMinPixels: 1, extruded: false, pickable: true, parameters: GLOW,
    }),
    new ScatterplotLayer({
      id: `${id}-dots`, data, getPosition: (d) => center(d[0]), getRadius: radius, radiusUnits: "pixels",
      getFillColor: fill, stroked: true, getLineColor: [255, 255, 255, 200], lineWidthMinPixels: 1,
      pickable: true, parameters: GLOW,
    }),
  ];
}

// PCA is offered when the filters keep two places to colour; otherwise its button is off and the map shows density.
function offerPca() {
  const off = !cells.some((d) => d[2]);
  const button = element.querySelector('.gx-layers button[data-layer="pca"]');
  button.disabled = off;
  button.title = off ? "Too few places with enough sentences for a PCA of these filters" : "";
  if (off && layer === "pca") switchLayer("density");
}

function switchLayer(name) {
  layer = name;
  element.querySelectorAll(".gx-layers button").forEach((b) => b.classList.toggle("on", b.dataset.layer === name));
}

function render() {
  offerPca();
  const { matches = [], similar = [], compare = [], selected } = shown;
  const busy = matches.length + similar.length + compare.length > 0;
  const most = matches.reduce((m, d) => Math.max(m, d[1]), 1);
  const widest = compare.reduce((m, d) => Math.max(m, Math.abs(d[1])), 1e-6);
  const lean = (d) => [...(d[1] >= 0 ? FIRST : SECOND), Math.round(80 + 175 * Math.abs(d[1]) / widest)];
  overlay.setProps({
    getTooltip: tooltip,
    onClick: ({ object }) => object && trigger("pick", { cell: object[0] }),
    layers: [
      new H3HexagonLayer({
        id: "cells", data: cells, beforeId: labels, getHexagon: (d) => d[0], getFillColor: colour,
        stroked: false, extruded: false, pickable: true, opacity: busy ? 0.25 : 0.9,
        parameters: layer === "density" ? GLOW : {}, updateTriggers: { getFillColor: layer },
      }),
      ...overlayLayers("matches", matches, (d) => [...MATCH, Math.round(110 + 145 * Math.sqrt(d[1] / most))],
        (d) => 3 + 7 * Math.sqrt(d[1] / most)),
      ...overlayLayers("similar", similar, (d) => [...ALIKE, Math.round(60 + 195 * Math.max(0, d[1]))], 5),
      ...overlayLayers("compare", compare, lean, (d) => 3 + 6 * Math.abs(d[1]) / widest),
      new H3HexagonLayer({
        id: "selected", data: selected ? [[selected]] : [], getHexagon: (d) => d[0], filled: false, stroked: true,
        extruded: false, getLineColor: [255, 255, 255, 255], lineWidthMinPixels: 2.5,
      }),
    ],
  });
  element.querySelector(".gx-alike").hidden = !selected || compare.length > 0;
  legend(matches.length > 0, similar.length > 0, compare.length > 0, shown.pca_label);
}

function swatch(colour, text, round) {
  return `<span class="gx-swatch${round ? " gx-round" : ""}" style="background: rgb(${colour.join(",")})"></span>` +
    `<span>${text}</span>`;
}

function legend(matches, similar, compare, pcaLabel) {
  const parts = {
    density: '<span class="gx-ramp"></span><span>fewer → more sentences about the land</span>',
    pca: `<span>PCA of each place's mean sentence vector, for ${pcaLabel}: similar colours, similar sentences</span>`,
    language: languages.map((code, i) => swatch(PALETTE[i], names[code] || code)).join("") + swatch(OTHER, "other"),
    source: Object.values(SOURCES).map(([text, colour]) => swatch(colour, text)).join(""),
  };
  let html = parts[layer];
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

// The detail follows the zoom: each band of zoom asks Python for its resolution, once when it changes.
let zoomed = null;
function resolutionFor(zoom) {
  if (zoom < 3) return 2;
  if (zoom < 4.5) return 3;
  if (zoom < 6) return 4;
  if (zoom < 7.5) return 5;
  return 6;
}
function followZoom() {
  const next = resolutionFor(map.getZoom());
  if (next !== zoomed) {
    zoomed = next;
    trigger("zoom", { resolution: next });
  }
}
map.on("moveend", followZoom);

map.on("load", () => {
  labels = map.getStyle().layers.find((l) => l.type === "symbol")?.id;
  refreshState();
  render();
  focus();
  followZoom();
});
watch("value", () => { refreshState(); render(); focus(); });
