// Whether two SVG drawings are the same. Chrome versions measure text a hair differently, so positions may
// differ by TOLERANCE pt. Everything else (elements, colours, words, the numbers written) must be equal.
const TOLERANCE = 0.25;
const NUMBER = /-?\d+(?:\.\d+)?(?:e-?\d+)?/g;
// The attributes that place or size a shape.
const PLACES = /(?<![-\w])(?:x|y|x1|x2|y1|y2|cx|cy|r|rx|ry|width|height|points|d)="([^"]*)"/g;

/** @type {(svg: string) => { places: number[], rest: string }} */
function split(svg) {
  /** @type {number[]} */
  const places = [];
  const rest = svg.replace(PLACES, (attribute, /** @type {string} */ value) => {
    places.push(...(value.match(NUMBER) ?? []).map(Number));
    return attribute.replace(NUMBER, "#");
  });
  return { places, rest };
}

/** @type {(a: string, b: string) => boolean} */
export function sameDrawing(a, b) {
  const [one, two] = [split(a), split(b)];
  return one.rest === two.rest && one.places.every((n, i) => Math.abs(n - two.places[i]) <= TOLERANCE);
}
