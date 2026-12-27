// Run:  npm test
import assert from "node:assert/strict";
import test from "node:test";
import { sameDrawing } from "./compare.mjs";

/** @type {(x: number, words: string, colour?: string) => string} */
const drawing = (x, words, colour = "#4E7A2C") =>
  `<svg><text x="${x}" fill="${colour}">${words}</text><path d="M${x},2 L3,-4.5"/></svg>`;

test("text measured a hair differently is the same drawing", () => {
  assert.ok(sameDrawing(drawing(10, "99.9M"), drawing(10.1, "99.9M")));
});

test("a shape that moved is another drawing", () => {
  assert.ok(!sameDrawing(drawing(10, "99.9M"), drawing(11, "99.9M")));
});

test("a number that changed is another drawing, however close", () => {
  assert.ok(!sameDrawing(drawing(10, "99.9M"), drawing(10, "99.8M")));
});

test("a colour that changed is another drawing", () => {
  assert.ok(!sameDrawing(drawing(10, "99.9M"), drawing(10, "99.9M", "#4E7A2D")));
});

test("a shape with more points is another drawing", () => {
  assert.ok(!sameDrawing('<path d="M1,2 L3,4"/>', '<path d="M1,2 L3,4 L5,6"/>'));
});
