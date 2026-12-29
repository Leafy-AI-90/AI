import test from "node:test";
import assert from "node:assert/strict";
import { quality, promote, recover } from "../src/reliability.ts";
import {
  frame,
  selectLeaf,
  accumulator,
  clickInput,
  parseConfig,
  point,
} from "../src/segmentation.ts";
const cfg = (opts = {}) =>
  parseConfig(
    JSON.stringify({
      format: "leafy-rgb-v2",
      version: "test",
      role: "leaf",
      trained: "2026-01-01",
      threshold: 0.5,
      size: 16,
      mode: "frame",
      instances: true,
      ...opts,
    }),
    "leaf",
  );
const mask = (rows) =>
  selectLeaf(
    Uint8Array.from(rows.join(""), Number),
    rows[0].length,
    rows.length,
    { x: 0, y: 0 },
    false,
    () => {},
  );
test("semantic forks, necks and crossing blades rejected", async () => {
  for (const rows of [
    ["10001", "10001", "11111", "10001", "10001"],
    ["110", "110", "100", "110", "110", "110"],
    ["101", "101", "111", "010", "010", "010"],
  ])
    await assert.rejects(mask(rows), /touching/);
  assert.equal((await mask(["100", "100", "010", "010"])).pixels, 2);
});
test("ambiguous instance scores fail closed and exclude prompts disambiguate", () => {
  const p = new Float32Array(512);
  p[0] = p[256] = 0.9;
  p[1] = 1;
  p[258] = 1;
  const tap = { x: 0, y: 0 };
  assert.throws(() => frame(p, 16, 16, cfg(), tap), /Multiple/);
  p[256] = 0.89;
  assert.throws(() => frame(p, 16, 16, cfg(), tap), /Multiple/);
  const result = frame(p, 16, 16, cfg(), tap, [{ x: 1, y: 0, negative: true }]);
  assert.equal(result[1], 0);
  assert.equal(result[2], 1);
  assert.throws(
    () => frame(p, 16, 16, cfg(), tap, [{ x: 3, y: 0 }]),
    /No leaf/,
  );
});
test("tap coordinates, click labels and frame grid share pixel centres", () => {
  const a = point(25, 50, 100, 100, 2, 1);
  assert.deepEqual(a, { x: 0, y: 0 });
  const prompts = [a, { x: 1, y: 0, negative: true }];
  const { dims, data } = clickInput(prompts, 2, 1, true);
  assert.deepEqual(dims, [1, 2, 3]);
  assert.deepEqual([...data], [0.25, 0.5, 1, 0.75, 0.5, 0]);
  assert.throws(() => clickInput(prompts, 2, 1));
  assert.throws(() => cfg({ multiClick: true }));
  assert.equal(point(0, 0, 0, 1, 2, 2), null);
});
test("12 MP accumulation uses at most a tile-height band", () => {
  for (const overlap of [0, 64]) {
    const sum = accumulator(
      4032,
      3024,
      cfg({ mode: "tiles", instances: false, size: 256, overlap }),
    );
    assert.equal(sum.workspaceBytes, overlap ? 4032 * 256 * 8 : 0);
  }
});
test("wrapped stripe finalizes prior rows exactly once", () => {
  const sum = accumulator(
    1,
    29,
    cfg({ mode: "tiles", instances: false, overlap: 8 }),
  );
  for (const y of [0, 8, 16])
    sum.add(0, y, new Float32Array(256).fill(y === 8 ? 0 : 1));
  assert.deepEqual([...sum.finish()], Array(29).fill(1));
});
test("flat, clipped and textured samples", () => {
  for (const [v, label] of [
    [0, "Too dark"],
    [255, "Overexposed"],
    [120, "Image may be blurred"],
  ])
    assert.equal(quality(new Uint8Array(48).fill(v), 4, 4).warning, label);
  assert.equal(
    quality(
      Uint8Array.from({ length: 48 }, (_, i) => (i % 2 ? 45 : 144)),
      4,
      4,
    ).warning,
    null,
  );
});
function disk(files, fail = false) {
  return {
    exists: (k) => k in files,
    remove: (k) => delete files[k],
    rename: async (a, b) => {
      if (fail && a === "staging") throw Error("storage");
      assert.ok(!(b in files));
      files[b] = files[a];
      delete files[a];
    },
    load: async (k) => {
      if (!files[k]) throw Error("invalid");
      return files[k];
    },
  };
}
test("offline cold restart and fallback after interrupted directory swap", async () => {
  for (const files of [
    { previous: "old" },
    { current: "", previous: "old" },
    { current: "old", staging: "partial" },
  ]) {
    assert.equal(await recover(disk(files)), "old");
    assert.equal(await recover(disk(files)), "old");
  }
});
test("replace, verify final path, roll back failed move or failed reopen", async () => {
  for (const [value, fail] of [
    ["new", false],
    ["new", true],
    ["", false],
  ]) {
    const files = { current: "old", staging: value };
    if (fail || !value) await assert.rejects(promote(disk(files, fail)));
    else await promote(disk(files));
    assert.equal(await recover(disk(files)), fail || !value ? "old" : "new");
  }
});
