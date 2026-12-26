// The Corpus Explorer's map, after explorer_base/assets/base.js: its sources, its language layer and its detail.
// `props.names` gives the languages with a colour of their own. A cell is [cell, sentences, PCA colour or null,
// most frequent language, main source].
const PALETTE = [
  [255, 107, 107], [255, 217, 61], [107, 203, 119], [77, 150, 255], [199, 125, 255],
  [255, 159, 28], [46, 196, 182], [241, 91, 181], [160, 196, 255], [230, 230, 230],
];
const OTHER = [90, 98, 114];
const names = props.names || {};
const languages = Object.keys(names);

start({
  sources: {
    website: ["Website", [255, 176, 0]],
    osm_description: ["OSM description", [126, 231, 135]],
    wikipedia: ["Wikipedia", [121, 192, 255]],
    wikivoyage: ["Wikivoyage", [210, 168, 255]],
  },
  unit: "relevant sentence",
  density: "sentences about the land",
  pca: (label) => `PCA of each place's mean sentence vector, for ${label}: similar colours, similar sentences`,
  tooFew: "Too few places with enough sentences for a PCA of these filters",
  layers: {
    language: {
      colour: (d, alpha) => [...(PALETTE[languages.indexOf(d[3])] || OTHER), alpha],
      note: (d) => names[d[3]] || d[3],
      legend: () => languages.map((code, i) => swatch(PALETTE[i], names[code] || code)).join("") +
        swatch(OTHER, "other"),
    },
  },
});

overlay.setProps({ onClick: ({ object }) => object && trigger("pick", { cell: object[0] }) });

// The detail follows the zoom: each band of zoom asks Python for its resolution when the map shows another. A
// comparison has one size of its own, so it stays as it is.
function resolutionFor(zoom) {
  if (zoom < 3) return 2;
  if (zoom < 4.5) return 3;
  if (zoom < 6) return 4;
  if (zoom < 7.5) return 5;
  return 6;
}
function followZoom() {
  const next = resolutionFor(map.getZoom());
  if (next !== shown.resolution && !shown.compare?.length) trigger("zoom", { resolution: next });
}
map.on("moveend", followZoom);
