import { encode } from "fast-png";
export type Role = "leaf" | "lesion";
export type Point = { x: number; y: number };
export type Prompt = Point & { negative?: boolean };
export class SelectionError extends Error {}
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
  multiClick?: boolean;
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
    (c.multiClick !== undefined &&
      (typeof c.multiClick !== "boolean" || (c.multiClick && !c.click))) ||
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
  if (![vw, vh, w, h].every((v) => Number.isFinite(v) && v > 0)) return null;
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
  // Row-major tiles let us finalize each row before reusing its ring slot.
  const rows = c.overlap ? Math.min(h, c.size) : 0;
  const total = new Float32Array(rows * w),
    weights = new Float32Array(rows * w),
    result = new Uint8Array(w * h);
  const axis = Array.from({ length: c.size }, (_, i) =>
    c.blend === "uniform"
      ? 1
      : Math.max(0.001, Math.sin((Math.PI * (i + 0.5)) / c.size) ** 2),
  );
  let first = 0;
  function flush(until: number) {
    if (!rows) return;
    while (first < until) {
      const off = (first % rows) * w;
      for (let i = 0; i < w; i++) {
        const k = off + i;
        if (!weights[k]) throw Error("Missing coverage");
        result[first * w + i] = Number(total[k] / weights[k] >= c.threshold);
        total[k] = weights[k] = 0;
      }
      first++;
    }
  }
  return {
    workspaceBytes: total.byteLength + weights.byteLength,
    add(x: number, y: number, p: Float32Array) {
      if (y < first) throw Error("Out of order");
      flush(y);
      for (let j = 0; j < Math.min(c.size, h - y); j++)
        for (let i = 0; i < Math.min(c.size, w - x); i++) {
          const v = p[j * c.size + i];
          if (!(v >= 0 && v <= 1)) throw Error("Invalid probability");
          if (!rows) {
            result[(y + j) * w + x + i] = Number(v >= c.threshold);
            continue;
          }
          const k = ((y + j) % rows) * w + x + i,
            weight = axis[i] * axis[j];
          total[k] += v * weight;
          weights[k] += weight;
        }
    },
    finish() {
      flush(h);
      return result;
    },
  };
}
export function clickInput(
  points: Prompt[],
  w: number,
  h: number,
  multi = false,
) {
  if (!points.length || (!multi && points.length > 1))
    throw Error("Invalid click count");
  const data = Float32Array.from(
    points.flatMap((p) => [
      (p.x + 0.5) / w,
      (p.y + 0.5) / h,
      ...(multi ? [p.negative ? 0 : 1] : []),
    ]),
  );
  return { data, dims: multi ? [1, points.length, 3] : [1, 2] };
}
export function frame(
  p: Float32Array,
  w: number,
  h: number,
  c: Config,
  tap?: Point,
  corrections: Prompt[] = [],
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
  if (c.instances && tap) {
    let second = -1;
    for (let k = 0; k < p.length; k += n) {
      const score = p[k + sample(tap.x, tap.y)];
      if (
        score < c.threshold ||
        corrections.some(
          (q) => p[k + sample(q.x, q.y)] >= c.threshold === !!q.negative,
        )
      )
        continue;
      if (score > best) {
        second = best;
        best = score;
        base = k;
      } else second = Math.max(second, score);
    }
    if (best < 0)
      throw new SelectionError(
        "No leaf matches the taps. Start again inside a blade.",
      );
    if (second >= 0 && best - second <= 0.05)
      throw new SelectionError(
        "Multiple leaves match. Tap a clearer area or add a correction.",
      );
  }
  const mask = new Uint8Array(w * h);
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      mask[y * w + x] = Number(p[base + sample(x, y)] >= c.threshold);
  if (corrections.some((q) => !!mask[q.y * w + q.x] === !!q.negative))
    throw new SelectionError(
      "The outline conflicts with your taps. Try again.",
    );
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
  if (!mask[seed]) throw new SelectionError("Tap inside a detected leaf.");
  if (!individual) {
    // Four-connectivity prevents a diagonal contact from joining blades.
    // Reuse a bounded frontier rather than reserving one uint32 per pixel.
    const queue = new Uint32Array(Math.min(mask.length, 8 * (w + h)));
    let head = 0,
      end = 0;
    const reject = () => {
      throw new SelectionError(
        "Possible touching blades. Isolate one leaf or use an instance model.",
      );
    };
    function push(i: number) {
      if (mask[i] !== 1) return;
      if (end - head >= queue.length) reject();
      mask[i] = 2;
      queue[end++ % queue.length] = i;
    }
    push(seed);
    while (head < end) {
      if (head % 65536 === 0) {
        await new Promise((r) => setTimeout(r, 0));
        check();
      }
      const i = queue[head++ % queue.length],
        x = i % w;
      if (x) push(i - 1);
      if (x < w - 1) push(i + 1);
      push(i - w);
      push(i + w);
    }
    const rows = new Uint32Array(h),
      cols = new Uint32Array(w);
    let l = w,
      r = 0,
      t = h,
      b = 0;
    for (let i = 0; i < mask.length; i++) {
      mask[i] = Number(mask[i] === 2);
      if (!mask[i]) continue;
      const x = i % w,
        y = Math.floor(i / w);
      l = Math.min(l, x);
      r = Math.max(r, x);
      t = Math.min(t, y);
      b = Math.max(b, y);
      rows[y]++;
      cols[x]++;
    }
    // Reject forks and narrow joins on either axis. Semantic masks cannot
    // resolve blades sharing a continuous silhouette without a visible seam.
    const vertical = b - t >= r - l,
      counts = vertical ? rows : cols;
    const start = vertical ? t : l,
      stop = vertical ? b : r;
    let peak = 0,
      valley = Infinity,
      split = 0;
    for (let a = start; a <= stop; a++) {
      const length = counts[a];
      if (length > valley * 1.75 && peak > valley * 1.75) reject();
      if (length >= peak) {
        peak = length;
        valley = length;
      } else valley = Math.min(valley, length);
      let runs = 0,
        inside = false;
      for (let j = vertical ? l : t; j <= (vertical ? r : b); j++) {
        const hit = !!mask[vertical ? a * w + j : j * w + a];
        if (hit && !inside) runs++;
        inside = hit;
      }
      if (runs > 1) split++;
    }
    if (split >= (stop - start + 1) * 0.03 || peak > (stop - start + 1) * 0.65)
      reject();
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
