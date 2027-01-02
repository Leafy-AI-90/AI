import { closeMarks, groups, spread } from "./rescue.ts";

// Colour checks on the analysed leaf box. Lab values follow OpenCV 8-bit
// scaling, so L runs from 0 to 255 and a, b are centred on 128.
const linear = Float64Array.from({ length: 256 }, (_, i) => {
  const v = i / 255;
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
});
const curve = (t: number) =>
  t > 0.008856 ? Math.cbrt(t) : 7.787 * t + 16 / 116;
export function lab(r: number, g: number, b: number) {
  const R = linear[r],
    G = linear[g],
    B = linear[b];
  const x = curve((0.412453 * R + 0.35758 * G + 0.180423 * B) / 0.950456),
    yy = 0.212671 * R + 0.71516 * G + 0.072169 * B,
    y = curve(yy),
    z = curve((0.019334 * R + 0.119193 * G + 0.950227 * B) / 1.088754);
  const light = yy > 0.008856 ? 116 * y - 16 : 903.3 * yy;
  return [
    Math.round(light * 2.55),
    Math.round(500 * (x - y) + 128),
    Math.round(200 * (y - z) + 128),
  ];
}
function percentile(values: number[], q: number) {
  values.sort((a, b) => a - b);
  const k = (values.length - 1) * q,
    i = Math.floor(k);
  const next = values[Math.min(i + 1, values.length - 1)];
  return values[i] + (next - values[i]) * (k - i);
}

// Drop the thin brown rim. Each mark keeps pixels at least `share` as far from
// surrounding leaf colour as its own core. A mark is never removed.
export function trimMarks(
  rgb: Uint8Array,
  marks: Uint8Array,
  w: number,
  h: number,
  share: number,
) {
  const out = new Uint8Array(w * h);
  const at = (i: number) => lab(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
  groups(
    marks,
    w,
    h,
    (g) => {
      let l = w,
        t = h,
        r = 0,
        b = 0;
      for (const i of g) {
        const x = i % w,
          y = (i - x) / w;
        l = Math.min(l, x);
        r = Math.max(r, x);
        t = Math.min(t, y);
        b = Math.max(b, y);
      }
      l = Math.max(0, l - 14);
      t = Math.max(0, t - 14);
      r = Math.min(w - 1, r + 14);
      b = Math.min(h - 1, b + 14);
      const bw = r - l + 1,
        bh = b - t + 1,
        mark = new Uint8Array(bw * bh);
      for (const i of g) mark[(Math.floor(i / w) - t) * bw + (i % w) - l] = 1;
      const near = spread(mark, bw, bh, 12, 1);
      const ring: number[][] = [];
      for (let i = 0; i < near.length; i++) {
        const q = (Math.floor(i / bw) + t) * w + (i % bw) + l;
        if (near[i] && !marks[q]) ring.push(at(q));
      }
      let kept = mark;
      if (ring.length >= 10) {
        const base = [0, 1, 2].map((c) =>
          percentile(
            ring.map((v) => v[c]),
            0.5,
          ),
        );
        const far = new Map<number, number>();
        for (const i of g) {
          const v = at(i);
          far.set(
            (Math.floor(i / w) - t) * bw + (i % w) - l,
            Math.hypot(v[0] - base[0], v[1] - base[1], v[2] - base[2]),
          );
        }
        const limit = share * percentile([...far.values()], 0.9);
        const core = new Uint8Array(mark.length);
        for (const [i, d] of far) if (d >= limit) core[i] = 1;
        const closed = closeMarks(core, bw, bh);
        let size = 0;
        for (let i = 0; i < closed.length; i++)
          size += closed[i] = closed[i] & mark[i];
        if (size >= 5) kept = closed;
      }
      for (let i = 0; i < kept.length; i++)
        if (kept[i]) out[(Math.floor(i / bw) + t) * w + (i % bw) + l] = 1;
      return false;
    },
    true,
  );
  return out;
}

// Large pale tan patch away from leaf edges. It is a prompt to look, and never
// adds area, because dry tissue has similar colour.
export function palePatch(
  rgb: Uint8Array,
  leaf: Uint8Array,
  w: number,
  h: number,
) {
  const n = w * h,
    weight = [1, 4, 6, 4, 1],
    wide = new Float32Array(3 * n),
    soft = new Uint8Array(3 * n);
  const mirror = (v: number, size: number) =>
    size === 1 ? 0 : v < 0 ? -v : v >= size ? 2 * size - 2 - v : v;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 3; c++)
        for (let k = -2; k <= 2; k++)
          wide[3 * (y * w + x) + c] +=
            weight[k + 2] * rgb[3 * (y * w + mirror(x + k, w)) + c];
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      for (let c = 0; c < 3; c++) {
        let v = 0;
        for (let k = -2; k <= 2; k++)
          v += weight[k + 2] * wide[3 * (mirror(y + k, h) * w + x) + c];
        soft[3 * (y * w + x) + c] = Math.round(v / 256);
      }
  // Lab values are whole numbers, so a count per level gives the median.
  const light = new Int16Array(n),
    red = new Int16Array(n),
    levels = [new Uint32Array(256), new Uint32Array(256)];
  let total = 0;
  for (let i = 0; i < n; i++) {
    if (!leaf[i]) continue;
    const v = lab(soft[3 * i], soft[3 * i + 1], soft[3 * i + 2]);
    light[i] = v[0];
    red[i] = v[1];
    levels[0][v[0]]++;
    levels[1][v[1]]++;
    total++;
  }
  if (!total) return false;
  const [midLight, midRed] = levels.map((a) => {
    let seen = 0,
      k = 0;
    while ((seen += a[k]) * 2 < total) k++;
    return k;
  });
  const hits = new Uint8Array(n);
  for (let i = 0; i < n; i++)
    if (leaf[i] && red[i] - midRed >= 20 && light[i] - midLight >= 20)
      hits[i] = 1;
  const patches = closeMarks(hits, w, h).map((v, i) => v & leaf[i]),
    inner = spread(leaf, w, h, 6, 0);
  let found = false;
  groups(
    patches,
    w,
    h,
    (g) => {
      if (g.length < 600) return false;
      let edge = 0;
      for (const i of g) edge += 1 - inner[i];
      if (edge <= 0.15 * g.length) found = true;
      return false;
    },
    true,
  );
  return found;
}
export const paleNotice =
  "Large pale patch seen. It may not be fully counted, so check this leaf by eye.";
