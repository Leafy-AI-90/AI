import test from "node:test";
import assert from "node:assert/strict";
import { decode } from "fast-png";
import { tiles, pack, stitch, measure, N } from "../src/tiles.ts";
import { csv } from "../src/csv.ts";

test("12 MP photo covers each source pixel exactly once", () => {
  const grid = [...tiles(4032, 3024)];
  assert.equal(grid.length, 192);
  assert.equal(
    grid.reduce((n, t) => n + t.width * t.height, 0),
    4032 * 3024,
  );
  assert.deepEqual(grid.at(-1), {
    originX: 3840,
    originY: 2816,
    width: 192,
    height: 208,
  });
});
test("NCHW conversion and black padding on a cropped edge", () => {
  const packed = pack([255, 128, 0, 255], 4, { width: 1, height: 1 });
  assert.equal(packed[0], 1);
  assert.equal(packed[N], Math.fround(128 / 255));
  assert.equal(packed[2 * N], 0);
  assert.equal(packed[1], 0);
  assert.equal(packed[N * 3 - 1], 0);
});
test("padded values are discarded and threshold is inclusive", () => {
  const out = new Uint8Array(257);
  const values = new Float32Array(N).fill(1);
  values[0] = 0.5;
  stitch(out, 257, [...tiles(257, 1)][1], values, 0.5);
  assert.equal(out[256], 1);
  assert.equal(
    out.reduce((a, b) => a + b),
    1,
  );
  values[0] = NaN;
  assert.throws(() => stitch(out, 257, [...tiles(257, 1)][1], values, 0.5));
});
test("diagonals across a four-tile seam, disjoint runs and packed PNG roundtrip", async () => {
  const w = 259,
    h = 258,
    mask = new Uint8Array(w * h);
  for (const [x, y] of [
    [255, 255],
    [256, 256],
    [258, 257],
    [0, 0],
    [2, 0],
    [1, 1],
  ])
    mask[y * w + x] = 1;
  const { count, area, png } = await measure(mask, w, h, () => {});
  assert.equal(count, 3);
  assert.equal(area, 6);
  const decoded = decode(png);
  assert.equal(decoded.width, w);
  assert.equal(decoded.height, h);
  assert.deepEqual(decoded.palette, [
    [0, 0, 0, 0],
    [0, 225, 255, 255],
  ]);
  assert.equal(decoded.data[0], 160);
  assert.equal(decoded.data[256 * 33 + 32], 128);
});
test("cancelling stops postprocessing", async () => {
  await assert.rejects(
    measure(new Uint8Array(512), 8, 64, () => {
      throw Error("cancel");
    }),
    /cancel/,
  );
});
test("missing data stays empty, real zeros are preserved and CSV escapes model versions", () => {
  const r = {
    id: "id",
    time: "date",
    width: 10,
    height: 20,
    count: null,
    area: null,
    version: null,
    trained: null,
    threshold: null,
  };
  const data = csv([r, { ...r, count: 0, area: 0, version: 'a,"b"' }]);
  assert.ok(data.includes('"20",,,,,,,,,,,,,\r\n'));
  assert.ok(data.includes('"0","0","a,""b"""'));
  assert.ok(!data.includes("severity"));
});
