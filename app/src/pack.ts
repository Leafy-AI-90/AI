import { SelectionError, type Point, type Role } from "./segmentation.ts";

// leafy-rgb-v3 packages hold several ONNX graphs. Older formats stay in
// segmentation.ts and keep their original single graph contract.
type Common = {
  format: "leafy-rgb-v3";
  version: string;
  trained: string | null;
  size: number;
};
export type LeafPack = Common & {
  role: "leaf";
  encoder: string;
  decoder: string;
  // Raw 0 to 255 value that the encoder normalizes to zero, used as padding.
  pad: number[];
  instances?: undefined;
  multiClick?: undefined;
};
export type RegionModel = { file: string; threshold: number };
export type RegionPack = Common & {
  role: "lesion";
  models: RegionModel[];
  // Number of models that must agree on a pixel.
  votes: number;
  // Optional second family. Its separate marks are added to agreed marks.
  rescue?: { models: RegionModel[]; votes: number };
  // Optional share from 0 to 1 for trimming brown rim off each mark.
  trim?: number;
  // Warn about large pale patches that the models tend to miss.
  pale?: boolean;
  overlap: number;
  minPixels: number;
  // Leaves wider than this many pixels are shrunk to it before analysis, but
  // a photo never drops below photoSize on its longest side.
  leafWidth: number;
  photoSize: number;
};
export type PackMeta = LeafPack | RegionPack;

const leafDefaults = {
  size: 1024,
  encoder: "encoder.onnx",
  decoder: "decoder.onnx",
  pad: [123.675, 116.28, 103.53],
};
const regionDefaults = {
  size: 256,
  overlap: 128,
  minPixels: 6,
  votes: 1,
  // Narrowest reviewed leaf among 1024 px development photos. Wider leaves keep
  // tested 1024 px scale, and only narrower ones are analysed larger.
  leafWidth: 137,
  photoSize: 1024,
};
const fileName = (v: unknown) =>
  typeof v === "string" && /^[\w-]{1,60}\.onnx$/.test(v);
const int = (v: unknown, lo: number, hi: number) =>
  Number.isInteger(v) && (v as number) >= lo && (v as number) <= hi;

const family = (c: { models?: unknown; votes?: unknown } | null) =>
  !!c &&
  Array.isArray(c.models) &&
  int(c.models.length, 1, 8) &&
  c.models.every(
    (x: RegionModel) => x && fileName(x.file) && Number.isFinite(x.threshold),
  ) &&
  new Set(c.models.map((x: RegionModel) => x.file)).size === c.models.length &&
  int(c.votes, 1, c.models.length);

export function parsePack(raw: string, role: Role): PackMeta {
  const m = JSON.parse(raw);
  const c = { ...(role === "leaf" ? leafDefaults : regionDefaults), ...m };
  c.trained ??= null;
  const date =
    c.trained === null ||
    (/^\d{4}-\d\d-\d\d$/.test(c.trained) &&
      Number.isFinite(Date.parse(c.trained)) &&
      new Date(c.trained).toISOString().slice(0, 10) === c.trained);
  let ok =
    c.format === "leafy-rgb-v3" &&
    c.role === role &&
    typeof c.version === "string" &&
    !!c.version.trim() &&
    c.version.length <= 64 &&
    date &&
    int(c.size, 16, 2048);
  if (role === "leaf")
    ok &&=
      fileName(c.encoder) &&
      fileName(c.decoder) &&
      c.encoder !== c.decoder &&
      Array.isArray(c.pad) &&
      c.pad.length === 3 &&
      c.pad.every(Number.isFinite);
  else
    ok &&=
      family(c) &&
      (c.rescue === undefined ||
        (family(c.rescue) &&
          c.models.length + c.rescue.models.length <= 8 &&
          !c.rescue.models.some((x: RegionModel) =>
            c.models.some((y: RegionModel) => y.file === x.file),
          ))) &&
      (c.trim === undefined ||
        (Number.isFinite(c.trim) && c.trim > 0 && c.trim < 1)) &&
      (c.pale === undefined || typeof c.pale === "boolean") &&
      int(c.overlap, 0, Math.floor(c.size * 0.875)) &&
      int(c.minPixels, 1, 10000) &&
      int(c.leafWidth, 16, 8192) &&
      int(c.photoSize, 256, 8192);
  if (!ok) throw Error("Incompatible model metadata");
  return c;
}
export function graphs(c: PackMeta) {
  return c.role === "leaf"
    ? [c.encoder, c.decoder]
    : [...c.models, ...(c.rescue?.models ?? [])].map((m) => m.file);
}
// Chat 95 archives carry graphs without metadata, so supply it by file name.
export function knownPack(names: string[], role: Role): string | null {
  const has = (...files: string[]) => files.every((f) => names.includes(f));
  if (role === "leaf" && has("encoder.onnx", "decoder.onnx"))
    return JSON.stringify({
      format: "leafy-rgb-v3",
      role,
      version: "MobileSAM 95",
    });
  if (role === "lesion" && has("LR_2027.onnx"))
    return JSON.stringify({
      format: "leafy-rgb-v3",
      role,
      version: "LR ASPP 2027",
      models: [{ file: "LR_2027.onnx", threshold: 4 }],
    });
  return null;
}

// Longest side fills the square. The remainder is padded right or below.
export function fit(w: number, h: number, size: number) {
  const scale = size / Math.max(w, h);
  return {
    w: Math.max(1, Math.floor(w * scale + 0.5)),
    h: Math.max(1, Math.floor(h * scale + 0.5)),
  };
}
export function padded(
  rgb: Uint8Array,
  w: number,
  h: number,
  size: number,
  pad: number[],
) {
  const n = size * size,
    out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    if (w < size || h < size) out.fill(pad[c], c * n, (c + 1) * n);
    for (let y = 0; y < h; y++)
      for (let x = 0, i = y * w * 3 + c, o = c * n + y * size; x < w; x++) {
        out[o + x] = rgb[i];
        i += 3;
      }
  }
  return out;
}
// Lift enclosed background above zero inside the valid w by h corner. Diagonal
// gaps count as closed, matching the Chat 92 and 95 flood fill.
export function fillHoles(
  logits: Float32Array,
  size: number,
  w: number,
  h: number,
) {
  const open = new Uint8Array(w * h),
    stack: number[] = [];
  const visit = (x: number, y: number) => {
    const i = y * w + x;
    if (open[i] || logits[y * size + x] > 0) return;
    open[i] = 1;
    stack.push(i);
  };
  for (let x = 0; x < w; x++) {
    visit(x, 0);
    visit(x, h - 1);
  }
  for (let y = 0; y < h; y++) {
    visit(0, y);
    visit(w - 1, y);
  }
  while (stack.length) {
    const i = stack.pop()!,
      x = i % w,
      y = (i - x) / w;
    if (x) visit(x - 1, y);
    if (x < w - 1) visit(x + 1, y);
    if (y) visit(x, y - 1);
    if (y < h - 1) visit(x, y + 1);
  }
  let filled = 0;
  for (let y = 0; y < h; y++)
    for (let x = 0; x < w; x++)
      if (!open[y * w + x] && !(logits[y * size + x] > 0)) {
        logits[y * size + x] = 1;
        filled++;
      }
  return filled;
}
// Take the best scoring mask, close its holes and map it to photo pixels.
export function leafMask(
  masks: Float32Array,
  scores: ArrayLike<number>,
  size: number,
  w: number,
  h: number,
  tap: Point,
) {
  const n = size * size;
  if (!scores.length || masks.length !== n * scores.length)
    throw Error("Incompatible leaf model output");
  let best = 0;
  for (let k = 0; k < scores.length; k++) {
    if (!Number.isFinite(scores[k])) throw Error("Invalid leaf score");
    if (scores[k] > scores[best]) best = k;
  }
  const logits = masks.subarray(best * n, (best + 1) * n);
  const f = fit(w, h, size);
  const tx = Math.min(f.w - 1, Math.floor(((tap.x + 0.5) * f.w) / w)),
    ty = Math.min(f.h - 1, Math.floor(((tap.y + 0.5) * f.h) / h));
  if (!(logits[ty * size + tx] > 0))
    throw new SelectionError("Tap missed the leaf. Tap clear leaf tissue.");
  fillHoles(logits, size, f.w, f.h);
  const out = new Uint8Array(w * h);
  // Visit only photo pixels near the leaf. Most of a 12 MP photo is skipped.
  let l = f.w,
    t = f.h,
    r = -1,
    b = -1;
  for (let y = 0; y < f.h; y++)
    for (let x = 0; x < f.w; x++)
      if (logits[y * size + x] > 0) {
        l = Math.min(l, x);
        r = Math.max(r, x);
        t = Math.min(t, y);
        b = y;
      }
  const x0 = Math.max(0, Math.floor(((l - 1) * w) / f.w)),
    x1 = Math.min(w, Math.ceil(((r + 2) * w) / f.w));
  const y0 = Math.max(0, Math.floor(((t - 1) * h) / f.h)),
    y1 = Math.min(h, Math.ceil(((b + 2) * h) / f.h));
  const columns = Array.from({ length: x1 - x0 }, (_, i) =>
    along(((x0 + i + 0.5) * f.w) / w - 0.5, f.w),
  );
  for (let y = y0; y < y1; y++) {
    const v = along(((y + 0.5) * f.h) / h - 0.5, f.h);
    const a = v.low * size,
      b = v.high * size;
    for (let x = x0; x < x1; x++) {
      const u = columns[x - x0];
      const p = logits[a + u.low],
        q = logits[a + u.high],
        s = logits[b + u.low],
        z = logits[b + u.high];
      if (p > 0 && q > 0 && s > 0 && z > 0) out[y * w + x] = 1;
      else if (
        (p > 0 || q > 0 || s > 0 || z > 0) &&
        (p * (1 - u.part) + q * u.part) * (1 - v.part) +
          (s * (1 - u.part) + z * u.part) * v.part >
          0
      )
        out[y * w + x] = 1;
    }
  }
  return out;
}
function along(at: number, length: number) {
  const p = Math.min(length - 1, Math.max(0, at)),
    low = Math.floor(p);
  return { low, high: Math.min(length - 1, low + 1), part: p - low };
}

// Width across the long axis, ignoring the outer 2% of pixels on each side.
export function leafWidth(mask: Uint8Array, w: number, h: number) {
  const step = Math.max(1, Math.floor(Math.sqrt((w * h) / 250000)));
  let n = 0,
    sx = 0,
    sy = 0,
    xx = 0,
    yy = 0,
    xy = 0;
  const points: number[] = [];
  for (let y = 0; y < h; y += step)
    for (let x = 0; x < w; x += step)
      if (mask[y * w + x]) {
        points.push(x, y);
        n++;
        sx += x;
        sy += y;
        xx += x * x;
        yy += y * y;
        xy += x * y;
      }
  if (!n) throw Error("Empty leaf");
  const a = xx / n - (sx / n) ** 2,
    b = yy / n - (sy / n) ** 2,
    c = xy / n - (sx / n) * (sy / n);
  const angle = 0.5 * Math.atan2(2 * c, a - b) + Math.PI / 2;
  const values = new Float32Array(n);
  for (let i = 0; i < n; i++)
    values[i] =
      points[2 * i] * Math.cos(angle) + points[2 * i + 1] * Math.sin(angle);
  values.sort();
  return (
    values[Math.floor((n - 1) * 0.98)] -
    values[Math.floor((n - 1) * 0.02)] +
    step
  );
}

export interface Plan {
  // Size of whole photo after scaling. Tiles sit on a fixed grid within it.
  w: number;
  h: number;
  tiles: Point[];
  // Scaled box that holds every tile, and matching box in photo pixels.
  box: { x: number; y: number; w: number; h: number };
  source: { x: number; y: number; w: number; h: number };
}
export function plan(
  leaf: Uint8Array,
  w: number,
  h: number,
  c: RegionPack,
): Plan {
  const scale = Math.min(
    1,
    Math.max(c.leafWidth / leafWidth(leaf, w, h), c.photoSize / Math.max(w, h)),
  );
  const sw = Math.max(1, Math.round(w * scale)),
    sh = Math.max(1, Math.round(h * scale));
  const step = c.size - c.overlap;
  const count = (length: number) =>
    1 + Math.max(0, Math.ceil((length - c.size) / step));
  const nx = count(sw),
    ny = count(sh);
  const used = new Uint8Array(nx * ny);
  const range = (s: number, n: number) =>
    [
      Math.max(0, Math.floor((s - c.size) / step) + 1),
      Math.min(n - 1, Math.floor(s / step)),
    ] as const;
  const across = Array.from({ length: w }, (_, x) =>
    range(Math.floor(((x + 0.5) * sw) / w), nx),
  );
  for (let y = 0; y < h; y++) {
    const [top, bottom] = range(Math.floor(((y + 0.5) * sh) / h), ny);
    for (let x = 0; x < w; x++) {
      if (!leaf[y * w + x]) continue;
      const [left, right] = across[x];
      for (let j = top; j <= bottom; j++)
        for (let i = left; i <= right; i++) used[j * nx + i] = 1;
    }
  }
  const tiles: Point[] = [];
  let l = sw,
    t = sh,
    r = 0,
    b = 0;
  used.forEach((hit, i) => {
    if (!hit) return;
    const x = (i % nx) * step,
      y = Math.floor(i / nx) * step;
    tiles.push({ x, y });
    l = Math.min(l, x);
    t = Math.min(t, y);
    r = Math.max(r, Math.min(sw, x + c.size));
    b = Math.max(b, Math.min(sh, y + c.size));
  });
  const x0 = Math.round((l * w) / sw),
    y0 = Math.round((t * h) / sh);
  return {
    w: sw,
    h: sh,
    tiles,
    box: { x: l, y: t, w: r - l, h: b - t },
    source: {
      x: x0,
      y: y0,
      w: Math.round((r * w) / sw) - x0,
      h: Math.round((b * h) / sh) - y0,
    },
  };
}
// Copy one tile from the scaled box. Area beyond the photo stays black.
export function tileInput(
  rgb: Uint8Array,
  p: Plan,
  t: Point,
  size: number,
  out: Float32Array,
) {
  const { box } = p,
    n = size * size;
  out.fill(0);
  const ox = t.x - box.x,
    oy = t.y - box.y;
  const tw = Math.min(size, box.w - ox),
    th = Math.min(size, box.h - oy);
  for (let y = 0; y < th; y++)
    for (let x = 0; x < tw; x++) {
      const i = ((oy + y) * box.w + ox + x) * 3,
        o = y * size + x;
      out[o] = rgb[i] / 255;
      out[o + n] = rgb[i + 1] / 255;
      out[o + 2 * n] = rgb[i + 2] / 255;
    }
  return out;
}
// Average overlapping logits, apply the cutoff, then drop tiny specks.
export function averager(p: Plan, size: number) {
  const { box } = p;
  const sum = new Float32Array(box.w * box.h),
    hits = new Uint8Array(box.w * box.h);
  return {
    add(t: Point, logits: Float32Array) {
      const ox = t.x - box.x,
        oy = t.y - box.y;
      const tw = Math.min(size, box.w - ox),
        th = Math.min(size, box.h - oy);
      for (let y = 0; y < th; y++)
        for (let x = 0; x < tw; x++) {
          const v = logits[y * size + x];
          if (!Number.isFinite(v)) throw Error("Invalid model score");
          const i = (oy + y) * box.w + ox + x;
          sum[i] += v;
          hits[i]++;
        }
    },
    finish(threshold: number, minPixels: number) {
      const mask = new Uint8Array(sum.length);
      for (let i = 0; i < sum.length; i++)
        if (hits[i] && Math.fround(sum[i] / hits[i]) >= threshold) mask[i] = 1;
      sum.fill(0);
      hits.fill(0);
      return despeckle(mask, box.w, box.h, minPixels);
    },
  };
}
// Remove 8-connected groups below the minimum pixel count.
export function despeckle(
  mask: Uint8Array,
  w: number,
  h: number,
  minimum: number,
) {
  const group: number[] = [];
  for (let s = 0; s < mask.length; s++) {
    if (mask[s] !== 1) continue;
    group.length = 0;
    group.push(s);
    mask[s] = 2;
    for (let k = 0; k < group.length; k++) {
      const x = group[k] % w,
        y = (group[k] - x) / w;
      for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++)
        for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++)
          if (mask[j * w + i] === 1) {
            mask[j * w + i] = 2;
            group.push(j * w + i);
          }
    }
    if (group.length < minimum) for (const i of group) mask[i] = 0;
  }
  for (let i = 0; i < mask.length; i++) mask[i] = mask[i] ? 1 : 0;
  return mask;
}
// Return agreed pixels to original photo coordinates, clipped to the leaf.
export function toPhoto(
  tally: Uint8Array,
  votes: number,
  p: Plan,
  leaf: Uint8Array,
  w: number,
) {
  const { box, source } = p,
    out = new Uint8Array(leaf.length);
  for (let y = 0; y < source.h; y++) {
    const row = Math.floor(((y + 0.5) * box.h) / source.h) * box.w;
    for (let x = 0; x < source.w; x++) {
      const i = (source.y + y) * w + source.x + x;
      if (
        leaf[i] &&
        tally[row + Math.floor(((x + 0.5) * box.w) / source.w)] >= votes
      )
        out[i] = 1;
    }
  }
  return out;
}
export function summary(affected: number, count: number) {
  if (!count)
    return "No marks detected. This does not confirm leaf is healthy.";
  const text = affected < 0.01 ? "under 0.01" : affected.toFixed(2);
  return "Suspected affected area: " + text + "% of visible leaf";
}
