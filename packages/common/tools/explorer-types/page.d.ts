// The types of the explorers' maps. Each explorer runs base.js then its own map.js as one script (corpus.json and
// photos.json check each pair), which finds on the page the names Gradio gives a script and the libraries that page.py
// loads. Only what the scripts use is described here. The packages of these libraries have types too, but installing
// them takes over 500 MB.

// --- Gradio: the element of the map's component, its values, and its events ------------------------------------------
declare const element: {
  // The parts of the map that page.py writes.
  querySelector(part: ".gx-map" | ".gx-legend" | ".gx-said"): HTMLElement;
  querySelector(button: ".gx-alike" | '.gx-layers button[data-layer="pca"]'): HTMLButtonElement;
  querySelectorAll(buttons: ".gx-layers button"): NodeListOf<HTMLButtonElement & { dataset: { layer: string } }>;
};
declare const props: {
  value: string; // the state of the map, as JSON
  names?: Record<string, string>; // the Corpus Explorer's languages: each code and its name
};
declare function trigger(event: "pick", data: { cell: string }): void;
declare function trigger(event: "similar", data: { cell?: string | null }): void;
declare function trigger(event: "zoom", data: { zoom: number } | { resolution: number }): void;
declare function watch(name: "value", changed: () => void): void;

// --- MapLibre: longitude, then latitude ------------------------------------------------------------------------------
type Place = [number, number];

declare namespace maplibregl {
  interface MapOptions {
    container: HTMLElement;
    style: string;
    center: Place;
    zoom: number;
    minZoom: number;
    maxZoom: number;
    attributionControl: { compact: boolean };
    renderWorldCopies: boolean;
    locale: { "Map.Title": string };
  }
  interface Click {
    lngLat: { lng: number; lat: number };
    point: { x: number; y: number };
  }
  // biome-ignore lint/suspicious/noShadowRestrictedNames: the library's own name for it
  class Map {
    constructor(options: MapOptions);
    addControl(control: NavigationControl | deck.MapboxOverlay, position?: "bottom-right"): void;
    flyTo(options: { center: Place; zoom: number; speed: number }): void;
    getBounds(): { contains(place: Place): boolean };
    getCanvas(): HTMLCanvasElement;
    getCenter(): Click["lngLat"];
    getStyle(): { layers: { id: string; type: string }[] };
    getZoom(): number;
    project(place: Click["lngLat"]): Click["point"];
    on(event: "click", listener: (click: Click) => void): void;
    on(event: "load" | "moveend" | "zoomend", listener: () => void): void;
  }
  class NavigationControl {
    constructor(options: { showCompass: boolean });
  }
}

// --- deck.gl ---------------------------------------------------------------------------------------------------------
type Colour = number[]; // red, green, blue and maybe alpha, from 0 to 255

declare namespace deck {
  type Row = [cell: string, ...rest: unknown[]]; // every row of the map's layers starts with its H3 cell
  interface Layer {
    id: string;
  }
  interface LayerOptions<R> {
    id: string;
    data: R[];
    beforeId?: string;
    stroked: boolean;
    filled?: boolean;
    pickable?: boolean;
    opacity?: number;
    getFillColor?: (row: R) => Colour;
    getLineColor?: Colour;
    lineWidthMinPixels?: number;
    parameters?: Record<string, string | boolean>;
    updateTriggers?: { getFillColor: string };
  }
  // What is under the pointer, if anything. A match has only the first two values of a cell of the map.
  interface Picked {
    object?: CellRow;
    layer: Layer | null;
  }
  class H3HexagonLayer<R extends Row> implements Layer {
    constructor(options: LayerOptions<R> & { getHexagon: (row: R) => string; extruded: boolean });
    id: string;
  }
  class ScatterplotLayer<R extends Row> implements Layer {
    constructor(
      options: LayerOptions<R> & {
        getPosition: (row: R) => Place;
        getRadius: number | ((row: R) => number);
        radiusUnits: "pixels";
      },
    );
    id: string;
  }
  class MapboxOverlay {
    constructor(options: { interleaved: boolean; layers: Layer[] });
    setProps(props: {
      layers: Layer[];
      getTooltip: (picked: Picked) => { text: string; className: string } | null;
    }): void;
    pickObject(at: { x: number; y: number; radius: number; layerIds: string[] }): { object: Row } | null;
  }
}

// --- h3-js: latitude, then longitude ---------------------------------------------------------------------------------
declare namespace h3 {
  function cellToLatLng(cell: string): Place;
  function latLngToCell(lat: number, lng: number, resolution: number): string;
  function gridDisk(cell: string, steps: number): string[];
  function getResolution(cell: string): number;
}

// --- The scripts' own: what Python sends, and what an app gives to `start` -------------------------------------------
// A cell of the map: its count, its PCA colour, then its most frequent values, the source last.
type CellRow = [cell: string, count: number, colour: string | null, ...main: string[]];
type Match = [cell: string, value: number];

interface Asked {
  resolution: number;
  filters: unknown;
}
interface State extends Asked {
  pca_label: string;
  matches?: Match[];
  similar?: Match[];
  compare?: Match[];
  selected?: string | null;
  focus?: boolean;
}
interface AppLayer {
  colour(d: CellRow, alpha: number): Colour;
  note(d: CellRow): string;
  legend(): string;
}
interface App {
  sources: Record<string, [name: string, colour: Colour]>;
  unit: string;
  density: string;
  pca(label: string | undefined): string;
  tooFew: string;
  layers: Record<string, AppLayer>;
}
