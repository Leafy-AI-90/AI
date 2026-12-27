import { encode } from "fast-png";

export const SIDE = 256,
  N = SIDE * SIDE;
export interface Tile {
  originX: number;
  originY: number;
  width: number;
  height: number;
}
export function* tiles(w: number, h: number): Generator<Tile> {
  for (let y = 0; y < h; y += SIDE)
    for (let x = 0; x < w; x += SIDE)
      yield {
        originX: x,
        originY: y,
        width: Math.min(w - x, SIDE),
        height: Math.min(h - y, SIDE),
      };
}

// PIL crop pads beyond the right and bottom edges with black, before normalization.
export function pack(data: ArrayLike<number>, channels: number, t: Tile) {
  const input = new Float32Array(N * 3);
  for (let y = 0, i = 0; y < t.height; y++)
    for (let x = 0; x < t.width; x++, i += channels) {
      const p = y * SIDE + x;
      input[p] = data[i] / 255;
      input[p + N] = data[i + 1] / 255;
      input[p + 2 * N] = data[i + 2] / 255;
    }
  return input;
}

export function stitch(
  mask: Uint8Array,
  w: number,
  t: Tile,
  prob: Float32Array,
  threshold: number,
) {
  for (let y = 0; y < t.height; y++)
    for (let x = 0; x < t.width; x++) {
      const p = prob[y * SIDE + x];
      if (!(p >= 0 && p <= 1)) throw Error("Invalid model probability.");
      mask[(t.originY + y) * w + t.originX + x] = p >= threshold ? 1 : 0;
    }
}

interface Run {
  start: number;
  end: number;
  label: number;
}
export const pause = () =>
  new Promise<void>((resolve) => setTimeout(resolve, 0));

// Label horizontal runs across the entire stitched image, including diagonal
// neighbours at tile seams. Only the active and previous row need labels.
export async function measure(
  mask: Uint8Array,
  w: number,
  h: number,
  check: () => void,
) {
  const stride = Math.ceil(w / 8),
    bits = new Uint8Array(stride * h);
  let count = 0,
    area = 0,
    prev: Run[] = [];
  const parents = new Int32Array(2 * w + 2);
  function root(i: number): number {
    while (parents[i] !== i) {
      parents[i] = parents[parents[i]];
      i = parents[i];
    }
    return i;
  }
  for (let y = 0; y < h; y++) {
    if (y % 64 === 0) {
      await pause();
      check();
    }
    const row: Run[] = [];
    let cursor = 0;
    for (const run of prev) parents[run.label] = run.label;
    for (let x = 0; x < w; ) {
      if (!mask[y * w + x]) {
        x++;
        continue;
      }
      const start = x;
      while (x < w && mask[y * w + x]) {
        bits[y * stride + (x >> 3)] |= 128 >> (x & 7);
        x++;
      }
      area += x - start;
      count++;
      const label = w + row.length;
      parents[label] = label;
      while (cursor < prev.length && prev[cursor].end < start - 1) cursor++;
      for (let j = cursor; j < prev.length && prev[j].start <= x; j++) {
        const a = root(prev[j].label),
          b = root(label);
        if (a !== b) {
          parents[a] = b;
          count--;
        }
      }
      row.push({ start, end: x - 1, label });
    }
    // Compact labels without retaining paths through earlier rows.
    const ids = new Map<number, number>();
    for (const r of row) {
      const key = root(r.label);
      if (!ids.has(key)) ids.set(key, ids.size);
      r.label = ids.get(key)!;
    }
    prev = row;
  }
  check();
  const png = encode({
    data: bits,
    width: w,
    height: h,
    depth: 1,
    channels: 1,
    palette: [
      [0, 0, 0, 0],
      [0, 225, 255, 255],
    ],
  });
  return { count, area, png };
}
