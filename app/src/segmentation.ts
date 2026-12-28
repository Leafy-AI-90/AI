import { encode } from "fast-png";
export type Role = "leaf" | "lesion";
export type Point = { x: number; y: number };
export type Config = {
  format: "leafy-rgb-v1" | "leafy-rgb-v2";
  role: Role;
  version: string;
  trained: string;
  threshold: number;
  size: number;
  overlap: number;
  blend: "uniform" | "hann";
  mean: number[];
  std: number[];
  scale: number;
  order: "RGB" | "BGR";
  mode: "tiles" | "frame";
  input: string;
  output: string;
  instances: boolean;
  click?: string;
};
export function parseConfig(raw: string, role: Role): Config {
  const m = JSON.parse(raw);
  const fail = () => {
    throw Error("Incompatible model metadata");
  };
  if (
    !m ||
    typeof m.version !== "string" ||
    !m.version.trim() ||
    m.version.length > 64 ||
    typeof m.trained !== "string" ||
    !/^\d{4}-\d\d-\d\d$/.test(m.trained) ||
    !Number.isFinite(Date.parse(m.trained)) ||
    new Date(m.trained).toISOString().slice(0, 10) !== m.trained ||
    !Number.isFinite(m.threshold) ||
    m.threshold <= 0 ||
    m.threshold >= 1
  )
    fail();
  const defaults = {
    role: "lesion",
    size: 256,
    overlap: 0,
    blend: "uniform",
    mean: [0, 0, 0],
    std: [1, 1, 1],
    scale: 1 / 255,
    order: "RGB",
    mode: "tiles",
    input: "rgb",
    output: "probability",
    instances: false,
  };
  const c: Config =
    m.format === "leafy-rgb-v1"
      ? {
          ...defaults,
          format: m.format,
          version: m.version,
          trained: m.trained,
          threshold: m.threshold,
        }
      : { ...defaults, ...m };
  if (
    c.format !== "leafy-rgb-v1" &&
    (c.format !== "leafy-rgb-v2" || m.role !== role)
  )
    fail();
  if (
    c.role !== role ||
    !Number.isInteger(c.size) ||
    c.size < 16 ||
    c.size > 2048 ||
    !Number.isInteger(c.overlap) ||
    c.overlap < 0 ||
    c.overlap > c.size * 0.875 ||
    !["hann", "uniform"].includes(c.blend) ||
    !["tiles", "frame"].includes(c.mode) ||
    !["RGB", "BGR"].includes(c.order) ||
    !Number.isFinite(c.scale) ||
    c.scale <= 0
  )
    fail();
  for (const v of [c.mean, c.std])
    if (!Array.isArray(v) || v.length !== 3 || !v.every(Number.isFinite))
      fail();
  if (
    c.std.some((x) => x <= 0) ||
    typeof c.instances !== "boolean" ||
    [c.input, c.output].some((x) => typeof x !== "string" || !x.trim()) ||
    (c.click !== undefined &&
      (typeof c.click !== "string" || !c.click.trim() || c.click === c.input))
  )
    fail();
  if (
    ((c.instances || c.click) && (role !== "leaf" || c.mode !== "frame")) ||
    (c.mode === "frame" && c.overlap)
  )
    fail();
  return c;
}
export function point(
  x: number,
  y: number,
  vw: number,
  vh: number,
  w: number,
  h: number,
) {
  const scale = Math.min(vw / w, vh / h);
  const px = Math.floor((x - (vw - w * scale) / 2) / scale),
    py = Math.floor((y - (vh - h * scale) / 2) / scale);
  return px >= 0 && py >= 0 && px < w && py < h ? { x: px, y: py } : null;
}
export function prepare(
  data: ArrayLike<number>,
  channels: number,
  w: number,
  h: number,
  c: Config,
) {
  const n = c.size ** 2,
    out = new Float32Array(n * 3);
  for (let k = 0; k < 3; k++) {
    const channel = c.order === "RGB" ? k : 2 - k;
    out.fill(-c.mean[k] / c.std[k], k * n, (k + 1) * n);
    for (let y = 0; y < h; y++)
      for (let x = 0; x < w; x++) {
        const v =
          (data[(y * w + x) * channels + channel] * c.scale - c.mean[k]) /
          c.std[k];
        out[k * n + y * c.size + x] = v;
        if (!Number.isFinite(out[k * n + y * c.size + x]))
          throw Error("Invalid normalization");
      }
  }
  return out;
}
export function starts(length: number, c: Config) {
  const a = [0];
  while (a[a.length - 1] + c.size < length)
    a.push(a[a.length - 1] + c.size - c.overlap);
  return a;
}
export function accumulator(w: number, h: number, c: Config) {
  const total = new Float32Array(w * h),
    weights = new Float32Array(w * h);
  const axis = Array.from({ length: c.size }, (_, i) =>
    c.blend === "uniform"
      ? 1
      : Math.max(0.001, Math.sin((Math.PI * (i + 0.5)) / c.size) ** 2),
  );
  return {
    add(x: number, y: number, p: Float32Array) {
      for (let j = 0; j < Math.min(c.size, h - y); j++)
        for (let i = 0; i < Math.min(c.size, w - x); i++) {
          const k = (y + j) * w + x + i,
            weight = axis[i] * axis[j],
            v = p[j * c.size + i];
          if (!(v >= 0 && v <= 1)) throw Error("Invalid probability");
          total[k] += v * weight;
          weights[k] += weight;
        }
    },
    finish() {
      const result = new Uint8Array(w * h);
      for (let i = 0; i < total.length; i++) {
        if (!weights[i]) throw Error("Missing coverage");
        result[i] = Number(total[i] / weights[i] >= c.threshold);
      }
      return result;
    },
  };
}
export function frame(
  p: Float32Array,
  w: number,
  h: number,
  c: Config,
  tap?: Point,
) {
  const n = c.size ** 2;
  const sample = (x: number, y: number) =>
    Math.floor(((y + 0.5) * c.size) / h) * c.size +
    Math.floor(((x + 0.5) * c.size) / w);
  let best = -1,
    base = 0;
  for (let i = 0; i < p.length; i++) {
    if (!(p[i] >= 0 && p[i] <= 1)) throw Error("Invalid probability");
  }
  if (c.instances && tap)
    for (let k = 0; k < p.length; k += n) {
      const score = p[k + sample(tap.x, tap.y)];
      if (score > best) {
        best = score;
        base = k;
      }
    }
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      mask[y * w + x] = Number(p[base + sample(x, y)] >= c.threshold);
  return mask;
}
export async function selectLeaf(
  mask: Uint8Array,
  w: number,
  h: number,
  tap: Point,
  individual: boolean,
  check: () => void,
) {
  const seed = tap.y * w + tap.x;
  if (!mask[seed]) throw Error("Tap inside a detected leaf.");
  if (!individual) {
    const queue = new Uint32Array(mask.length);
    let end = 1;
    mask[seed] = 2;
    queue[0] = seed;
    for (let i = 0; i < end; i++) {
      if (i % 65536 === 0) {
        await new Promise((r) => setTimeout(r, 0));
        check();
      }
      const k = queue[i],
        x = k % w;
      for (let j = k - w; j <= k + w; j += w)
        for (let t = j - (x > 0 ? 1 : 0); t <= j + (x < w - 1 ? 1 : 0); t++)
          if (mask[t] === 1) {
            mask[t] = 2;
            queue[end++] = t;
          }
    }
    for (let i = 0; i < mask.length; i++) mask[i] = Number(mask[i] === 2);
  }
  const stride = Math.ceil(w / 4),
    bits = new Uint8Array(stride * h);
  let pixels = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++) {
      const i = y * w + x;
      if (!mask[i]) continue;
      pixels++;
      const edge =
        !x ||
        x === w - 1 ||
        !mask[i - 1] ||
        !mask[i + 1] ||
        !mask[i - w] ||
        !mask[i + w];
      bits[y * stride + (x >> 2)] |= (edge ? 2 : 1) << (6 - 2 * (x % 4));
    }
  const png = encode({
    width: w,
    height: h,
    depth: 2,
    channels: 1,
    data: bits,
    palette: [
      [0, 0, 0, 0],
      [72, 255, 140, 78],
      [130, 255, 176, 255],
    ],
  });
  return { mask, pixels, png, tap };
}
export type Selection = Awaited<ReturnType<typeof selectLeaf>>;
export function intersect(mask: Uint8Array, leaf: Uint8Array) {
  if (mask.length !== leaf.length) throw Error("Mask dimensions differ");
  for (let i = 0; i < mask.length; i++) mask[i] &= leaf[i];
  return mask;
}
export function percent(area: number | null, pixels?: number | null) {
  return area !== null && pixels && pixels > 0 ? (100 * area) / pixels : null;
}
