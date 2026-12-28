import test from "node:test";
import assert from "node:assert/strict";
import { decode } from "fast-png";
import {
  parseConfig,
  point,
  selectLeaf,
  intersect,
  percent,
  prepare,
  accumulator,
  starts,
  frame,
} from "../src/segmentation.ts";
import { csv } from "../src/csv.ts";
import { measure } from "../src/tiles.ts";
const base = {
  format: "leafy-rgb-v1",
  threshold: 0.5,
  version: "test",
  trained: "2026-02-28",
};
const config = (opts = {}) =>
  parseConfig(
    JSON.stringify({
      ...base,
      format: "leafy-rgb-v2",
      role: "leaf",
      size: 16,
      ...opts,
    }),
    "leaf",
  );
test("v1 maps only to original lesion contract", () => {
  const c = parseConfig(JSON.stringify(base), "lesion");
  assert.equal(c.size, 256);
  assert.equal(c.overlap, 0);
  assert.equal(c.input, "rgb");
  assert.throws(() => parseConfig(JSON.stringify(base), "leaf"));
  assert.equal(prepare([255, 0, 0], 3, 1, 1, c)[0], 1);
});
test("invalid contracts are rejected", () => {
  for (const x of [
    { format: "other" },
    { threshold: null },
    { role: "lesion" },
    { overlap: 16 },
    { std: [0, 1, 1] },
    { click: "xy" },
    { instances: true },
    { trained: "2026-02-29" },
    { mode: "frame", overlap: 1 },
  ])
    assert.throws(() => config(x));
});
test("BGR normalization and edge padding", () => {
  const v = prepare(
    [12, 34, 56, 255],
    4,
    1,
    1,
    config({ order: "BGR", scale: 1, mean: [2, 4, 6], std: [2, 1, 1] }),
  );
  assert.deepEqual([v[0], v[256], v[512], v[1]], [27, 30, 6, -1]);
});
test("letterbox and pillarbox tap mapping", () => {
  assert.equal(point(20, 4, 100, 100, 200, 100), null);
  assert.equal(point(90, 30, 100, 100, 100, 200), null);
  assert.deepEqual(point(50, 50, 100, 100, 200, 100), { x: 100, y: 50 });
});
test("overlap weights precede threshold and cover padded edges", () => {
  for (const blend of ["uniform", "hann"]) {
    const c = config({ overlap: 8, blend });
    assert.deepEqual(starts(22, c), [0, 8]);
    const a = accumulator(22, 1, c);
    a.add(0, 0, new Float32Array(256).fill(1));
    a.add(8, 0, new Float32Array(256));
    const m = a.finish();
    assert.equal(m[8], 1);
    assert.equal(m[15], blend === "uniform" ? 1 : 0);
    assert.equal(m[21], 0);
  }
});
test("frame channels use the tap and preserve disconnected visible parts", async () => {
  const c = config({ instances: true, mode: "frame", click: "point" });
  const values = new Float32Array(512);
  values[0] = 0.6;
  values[256] = 0.9;
  values[511] = 1;
  const tap = { x: 0, y: 0 };
  const selected = await selectLeaf(
    frame(values, 16, 16, c, tap),
    16,
    16,
    tap,
    true,
    () => {},
  );
  assert.equal(selected.pixels, 2);
  assert.equal(decode(selected.png).width, 16);
});
test("selection clips lesions before component count and area", async () => {
  const s = await selectLeaf(
    Uint8Array.of(1, 1, 1, 0, 1),
    5,
    1,
    { x: 1, y: 0 },
    false,
    () => {},
  );
  const r = await measure(
    intersect(Uint8Array.of(1, 0, 1, 1, 1), s.mask),
    5,
    1,
    () => {},
  );
  assert.equal(r.count, 2);
  assert.equal(r.area, 2);
  assert.equal(percent(r.area, s.pixels), 200 / 3);
  assert.equal(percent(0, 4), 0);
  assert.equal(percent(0, 0), null);
  assert.equal(percent(null, 4), null);
  await assert.rejects(
    selectLeaf(new Uint8Array(1), 1, 1, { x: 0, y: 0 }, false, () => {}),
  );
});
