// The Photos Explorer's map, after explorer_base/assets/base.js: its platforms and its detail.
// A cell is [cell, photos, PCA colour or null, main platform].
start({
  sources: {
    flickr: ["Flickr", [255, 176, 0]],
    mapillary: ["Mapillary", [126, 231, 135]],
    inaturalist: ["iNaturalist", [121, 192, 255]],
    wikimedia: ["Wikimedia", [210, 168, 255]],
    snapshotusa: ["Snapshot USA", [255, 217, 61]],
    wildobs: ["WildObs", [46, 196, 182]],
    iwildcam: ["iWildCam", [241, 91, 181]],
    wildlife_insights: ["Wildlife Insights", [160, 196, 255]],
  },
  unit: "photo",
  density: "photos",
  pca: (label) => `PCA of each place's mean caption vector, for ${label}: similar colours, similar photos`,
  tooFew: "Too few places for a PCA of these platforms",
});

// The server picks the Detail size of a zoom. A comparison has one size of its own, so it stays as it is.
map.on("zoomend", () => {
  if (!shown.compare?.length) trigger("zoom", { zoom: map.getZoom() });
});
