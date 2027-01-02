import test from "node:test";
import assert from "node:assert/strict";
import { zipSync } from "fflate";
import { entries, extract } from "../src/zip.ts";
import {
  despeckle,
  fillHoles,
  fit,
  graphs,
  knownPack,
  leafMask,
  leafWidth,
  padded,
  parsePack,
  plan,
  summary,
} from "../src/pack.ts";
import { findRegions, leafEngine } from "../src/engine.ts";
import { palePatch, trimMarks } from "../src/colour.ts";
import { addRescue } from "../src/rescue.ts";
import { parseConfig } from "../src/segmentation.ts";

const regions = (o = {}) =>
  parsePack(
    JSON.stringify({
      format: "leafy-rgb-v3",
      role: "lesion",
      version: "t",
      models: [{ file: "a.onnx", threshold: 4 }],
      ...o,
    }),
    "lesion",
  );
const hooks = { check() {}, progress() {} };
class Tensor {
  constructor(type, data, dims) {
    Object.assign(this, { type, data, dims });
  }
}
const source = (bytes) => ({
  size: bytes.length,
  read: (at, n) => bytes.slice(at, at + n),
});

test("v3 metadata, Chat 95 archives and older formats", () => {
  const c = regions();
  assert.deepEqual(
    [c.size, c.overlap, c.votes, c.trained],
    [256, 128, 1, null],
  );
  for (const bad of [
    { models: [] },
    { models: [{ file: "../a.onnx", threshold: 4 }] },
    { votes: 2 },
    { rescue: {} },
    { trim: 1 },
    { pale: 1 },
    { rescue: { models: [{ file: "b.onnx", threshold: 4 }], votes: 2 } },
    { rescue: { models: [{ file: "a.onnx", threshold: 4 }], votes: 1 } },
    { trained: "2026-02-30" },
    { role: "leaf" },
    { format: "leafy-rgb-v2" },
  ])
    assert.throws(() => regions(bad), undefined, JSON.stringify(bad));
  const leaf = parsePack(
    knownPack(["encoder.onnx", "decoder.onnx"], "leaf"),
    "leaf",
  );
  assert.deepEqual(graphs(leaf), ["encoder.onnx", "decoder.onnx"]);
  const pair = parsePack(
    knownPack(["V4.onnx", "LR_2027.onnx"], "lesion"),
    "lesion",
  );
  assert.deepEqual(pair.models, [{ file: "LR_2027.onnx", threshold: 4 }]);
  assert.equal(knownPack(["model.onnx"], "lesion"), null);
  const old = { version: "a", trained: "2026-01-01", threshold: 0.5 };
  assert.equal(
    parseConfig(JSON.stringify({ ...old, format: "leafy-rgb-v1" }), "lesion")
      .size,
    256,
  );
});
test("ZIP entries stream in chunks, and damaged files are refused", async () => {
  let seed = 7;
  const data = Uint8Array.from(
    { length: 2500000 },
    () => (seed = (seed * 48271) % 2147483647) >> 9,
  );
  for (const level of [0, 6]) {
    const zip = zipSync({ "demo/LR_2027.onnx": data }, { level });
    const [entry] = entries(source(zip));
    assert.equal(entry.name, "LR_2027.onnx");
    const parts = [];
    await extract(source(zip), entry, (c) => parts.push(c.slice()));
    assert.ok(parts.length > 1);
    assert.ok(Buffer.concat(parts).equals(Buffer.from(data)));
    const broken = zip.slice();
    broken[1000] ^= 1;
    await assert.rejects(extract(source(broken), entry, () => {}));
  }
  assert.throws(() => entries(source(new Uint8Array(100))), /ZIP/);
});
test("longest side is resized and remainder padded", () => {
  assert.deepEqual(fit(4032, 3024, 1024), { w: 1024, h: 768 });
  assert.deepEqual(fit(3024, 4032, 1024), { w: 768, h: 1024 });
  assert.deepEqual(fit(1024, 1024, 1024), { w: 1024, h: 1024 });
  const p = padded(Uint8Array.of(9, 8, 7, 6, 5, 4), 2, 1, 2, [1.5, 2.5, 3.5]);
  assert.deepEqual([...p], [9, 6, 1.5, 1.5, 8, 5, 2.5, 2.5, 7, 4, 3.5, 3.5]);
});
test("enclosed holes fill, border gaps stay open and padding is ignored", () => {
  const rows = ["1111.", "1011.", "1101.", "1110.", "....."];
  const z = Float32Array.from(rows.join(""), (c) => (c === "1" ? 1 : -1));
  // Last gap touches bottom edge of the valid 4 by 4 area.
  assert.equal(fillHoles(z, 5, 4, 4), 2);
  assert.equal(z[6] > 0 && z[12] > 0, true);
  assert.equal(z[18], -1);
});
test("best mask maps to photo pixels without shift, and a missed tap is refused", () => {
  const size = 16,
    masks = new Float32Array(2 * 256).fill(-1);
  // Valid area of a 64 by 32 photo is 16 by 8. Leaf covers columns 4 to 7.
  for (let y = 0; y < 16; y++)
    for (let x = 4; x < 8; x++) masks[256 + y * 16 + x] = 1;
  const m = leafMask(masks, [0.1, 0.9], size, 64, 32, { x: 20, y: 9 });
  const on = [...m.subarray(64 * 9, 64 * 10)].flatMap((v, x) => (v ? [x] : []));
  assert.deepEqual([on[0], on.at(-1), on.length], [16, 31, 16]);
  assert.throws(
    () => leafMask(masks, [0.1, 0.9], size, 64, 32, { x: 2, y: 9 }),
    /missed/,
  );
});
test("tiles cover only the leaf and wide leaves are scaled", () => {
  const w = 1024,
    h = 1024,
    leaf = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) leaf.fill(1, y * w + 300, y * w + 380);
  const p = plan(leaf, w, h, regions());
  assert.equal(p.w, 1024);
  assert.equal(p.tiles.length, 14);
  assert.deepEqual(p.source, { x: 128, y: 0, w: 384, h: 1024 });
  assert.equal(
    plan(new Uint8Array(w * h).fill(1), w, h, regions()).tiles.length,
    49,
  );
  const W = 4032,
    H = 3024,
    big = new Uint8Array(W * H);
  for (let y = 1000; y < 1900; y++) big.fill(1, y * W, (y + 1) * W);
  assert.ok(Math.abs(leafWidth(big, W, H) - 864) < 12);
  const q = plan(big, W, H, regions());
  assert.deepEqual([q.w, q.h], [1024, 768]);
});
test("a narrow leaf keeps tested scale at any photo resolution", () => {
  // Same leaf 140 px wide at 1024 px, and 551 px wide at 12 MP.
  const at = (w, h) => {
    const k = w / 1024,
      leaf = new Uint8Array(w * h);
    for (let y = 0; y < h; y++)
      leaf.fill(1, y * w + Math.round(400 * k), y * w + Math.round(540 * k));
    return plan(leaf, w, h, regions());
  };
  const small = at(1024, 768),
    big = at(4032, 3024);
  assert.deepEqual([big.w, big.h], [small.w, small.h]);
  assert.deepEqual(big.tiles, small.tiles);
  // A much narrower leaf is analysed larger, up to original pixels.
  const thin = new Uint8Array(4032 * 3024);
  for (let y = 0; y < 3024; y++) thin.fill(1, y * 4032 + 900, y * 4032 + 1180);
  assert.ok(plan(thin, 4032, 3024, regions()).w > 1900);
});
test("tiny groups drop while diagonal groups of 6 stay", () => {
  const m = new Uint8Array(100);
  for (let i = 0; i < 6; i++) m[i * 11] = 1;
  m.fill(1, 90, 95);
  assert.equal(
    despeckle(m, 10, 10, 6).reduce((a, b) => a + b),
    6,
  );
});
const photoOf = (w, h, calls = []) => ({
  key: "p",
  w,
  h,
  read: async (r, ow, oh) => {
    calls.push([r, ow, oh]);
    return new Uint8Array(ow * oh * 3);
  },
});
test("vote, clipping, rotated size and one loaded model at a time", async () => {
  const w = 300,
    h = 600,
    leaf = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) leaf.fill(1, y * w + 100, y * w + 200);
  let live = 0;
  const level = { "a.onnx": 5, "b.onnx": 5, "c.onnx": 3 };
  const rt = {
    Tensor,
    create: async (k) => {
      assert.equal(++live, 1);
      return {
        run: async () => ({
          logits: new Tensor("float32", new Float32Array(65536).fill(level[k])),
        }),
        release: async () => void live--,
      };
    },
  };
  const area = async (votes) => {
    const models = Object.keys(level).map((file) => ({ file, threshold: 4 }));
    const r = await findRegions(
      rt,
      regions({ models, votes }),
      photoOf(w, h),
      leaf,
      hooks,
    );
    return r.mask.reduce((a, b) => a + b);
  };
  assert.equal(await area(2), 100 * h);
  assert.equal(await area(3), 0);
  await assert.rejects(
    findRegions(rt, regions(), photoOf(w, h), leaf, {
      ...hooks,
      check() {
        if (live) throw Error("Cancelled");
      },
    }),
    /Cancelled/,
  );
  assert.equal(live, 0);
});
test("second tap reuses encoder result until photo changes or release", async () => {
  const c = parsePack(
    JSON.stringify({
      format: "leafy-rgb-v3",
      role: "leaf",
      version: "t",
      size: 16,
    }),
    "leaf",
  );
  const runs = { encoder: 0, decoder: 0 };
  let live = 0,
    point;
  const rt = {
    Tensor,
    create: async (k) => {
      live++;
      const name = k.split(".")[0];
      return {
        run: async (feed) => {
          runs[name]++;
          if (name === "encoder")
            return { embedding: new Tensor("float32", new Float32Array(4)) };
          point = [...feed.xy.data];
          return {
            masks: new Tensor("float32", new Float32Array(256).fill(1)),
            scores: new Tensor("float32", Float32Array.of(1)),
          };
        },
        release: async () => void live--,
      };
    },
  };
  const e = leafEngine(rt, c),
    photo = photoOf(64, 32);
  await e.select(photo, { x: 32, y: 16 }, hooks);
  assert.deepEqual(point, [8, 4]);
  await e.select(photo, { x: 5, y: 5 }, hooks);
  assert.deepEqual([runs.encoder, runs.decoder, live], [1, 2, 1]);
  await e.select({ ...photo, key: "other" }, { x: 5, y: 5 }, hooks);
  assert.equal(runs.encoder, 2);
  await e.release();
  assert.equal(live, 0);
  await e.select({ ...photo, key: "other" }, { x: 5, y: 5 }, hooks);
  assert.equal(runs.encoder, 3);
});
test("result wording", () => {
  assert.equal(
    summary(4.448, 3),
    "Suspected affected area: 4.45% of visible leaf",
  );
  assert.equal(
    summary(0.001, 1),
    "Suspected affected area: under 0.01% of visible leaf",
  );
  assert.equal(
    summary(0, 0),
    "No marks detected. This does not confirm leaf is healthy.",
  );
});

test("rescue adds separate marks whole and ignores marks near primary", () => {
  const w = 80,
    h = 60,
    draw = (...boxes) => {
      const m = new Uint8Array(w * h);
      for (const [x, y, a, b] of boxes)
        for (let j = y; j < y + b; j++) m.fill(1, j * w + x, j * w + x + a);
      return m;
    };
  const primary = draw([10, 10, 6, 6]);
  // Near mark sits 6 px away. Far mark is split by a 2 px break.
  const near = draw([22, 10, 5, 5]),
    far = draw([50, 30, 8, 8], [60, 30, 8, 8]);
  const both = near.map((v, i) => v | far[i]);
  const out = addRescue(primary, both, w, h);
  assert.equal(out[12 * w + 24], 0);
  assert.equal(out[12 * w + 12], 1);
  assert.equal(out[34 * w + 59], 1);
  assert.equal(out[34 * w + 52], 1);
  assert.deepEqual(addRescue(primary, near, w, h), primary);
  const c = regions({
    rescue: { models: [{ file: "b.onnx", threshold: 4 }], votes: 1 },
  });
  assert.deepEqual(graphs(c), ["a.onnx", "b.onnx"]);
});

test("trim keeps dark core, drops rim and never removes a mark", () => {
  const w = 90,
    h = 70,
    rgb = new Uint8Array(3 * w * h),
    marks = new Uint8Array(w * h);
  const paint = (x, y, a, b, colour, mark) => {
    for (let j = y; j < y + b; j++)
      for (let i = x; i < x + a; i++) {
        rgb.set(colour, 3 * (j * w + i));
        if (mark) marks[j * w + i] = 1;
      }
  };
  paint(0, 0, w, h, [110, 150, 60]);
  paint(20, 20, 30, 20, [125, 140, 60], true);
  paint(24, 24, 22, 12, [50, 25, 20], true);
  const out = trimMarks(rgb, marks, w, h, 0.4);
  assert.equal(
    out.reduce((a, v) => a + v, 0),
    22 * 12,
  );
  assert.equal(out[30 * w + 30], 1);
  assert.equal(out[21 * w + 21], 0);
  // Mark with no contrast stays whole.
  paint(0, 0, w, h, [110, 150, 60]);
  assert.deepEqual(trimMarks(rgb, marks, w, h, 0.4), marks);
});
test("pale notice needs a large pale patch inside the leaf", () => {
  const w = 120,
    h = 100,
    leaf = new Uint8Array(w * h).fill(1);
  for (let x = 0; x < w; x++)
    for (const y of [0, 1, h - 2, h - 1]) leaf[y * w + x] = 0;
  const photo = (x, y, a, b) => {
    const rgb = new Uint8Array(3 * w * h);
    for (let j = 0; j < h; j++)
      for (let i = 0; i < w; i++)
        rgb.set(
          i >= x && i < x + a && j >= y && j < y + b
            ? [235, 185, 145]
            : [90, 130, 60],
          3 * (j * w + i),
        );
    return rgb;
  };
  assert.equal(palePatch(photo(40, 35, 40, 30), leaf, w, h), true);
  assert.equal(palePatch(photo(40, 35, 12, 12), leaf, w, h), false);
  assert.equal(palePatch(photo(0, 2, 120, 8), leaf, w, h), false);
});
