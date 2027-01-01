import type * as Ort from "onnxruntime-react-native";
import {
  averager,
  fit,
  leafMask,
  padded,
  plan,
  tileInput,
  toPhoto,
  type LeafPack,
  type RegionPack,
} from "./pack.ts";
import type { Point } from "./segmentation.ts";
import { pause } from "./tiles.ts";

// Inference for v3 packages. Photo reading and sessions are passed in, so the
// same code runs on the phone and in Node checks.
export type Region = { x: number; y: number; w: number; h: number };
export interface Photo {
  key: string;
  w: number;
  h: number;
  read: (r: Region, w: number, h: number) => Promise<Uint8Array>;
}
export interface Runtime {
  Tensor: typeof Ort.Tensor;
  create: (file: string) => Promise<Ort.InferenceSession>;
}
export interface Hooks {
  check: () => void;
  progress: (done: number, total: number) => void;
}
function floats(t: Ort.Tensor | undefined, length?: number) {
  if (
    !t ||
    !(t.data instanceof Float32Array) ||
    (length !== undefined && t.data.length !== length)
  )
    throw Error("Incompatible model output");
  return t.data;
}

// Keeps one encoder result and the small decoder between taps on one photo.
export function leafEngine(rt: Runtime, c: LeafPack) {
  let cached: { key: string; embedding: Ort.Tensor } | null = null;
  let decoder: Ort.InferenceSession | null = null;
  let queue: Promise<unknown> = Promise.resolve();
  function serial<T>(job: () => Promise<T>): Promise<T> {
    const next = queue.then(job);
    queue = next.catch(() => {});
    return next;
  }
  return {
    select: (photo: Photo, tap: Point, hooks: Hooks) =>
      serial(async () => {
        const f = fit(photo.w, photo.h, c.size);
        const key = [photo.key, photo.w, photo.h].join("|");
        hooks.check();
        if (cached?.key !== key) {
          cached = null;
          hooks.progress(0, 2);
          await pause();
          const rgb = await photo.read(
            { x: 0, y: 0, w: photo.w, h: photo.h },
            f.w,
            f.h,
          );
          const input = new rt.Tensor(
            "float32",
            padded(rgb, f.w, f.h, c.size, c.pad),
            [1, 3, c.size, c.size],
          );
          hooks.check();
          const encoder = await rt.create(c.encoder);
          try {
            const { embedding } = await encoder.run({ rgb: input });
            floats(embedding);
            cached = { key, embedding };
          } finally {
            await encoder.release();
          }
        }
        hooks.check();
        hooks.progress(1, 2);
        await pause();
        decoder ??= await rt.create(c.decoder);
        const xy = new rt.Tensor(
          "float32",
          Float32Array.of((tap.x * f.w) / photo.w, (tap.y * f.h) / photo.h),
          [1, 1, 2],
        );
        const out = await decoder.run({ embedding: cached.embedding, xy });
        hooks.check();
        return leafMask(
          floats(out.masks),
          floats(out.scores),
          c.size,
          photo.w,
          photo.h,
          tap,
        );
      }),
    release: () =>
      serial(async () => {
        cached = null;
        const old = decoder;
        decoder = null;
        await old?.release();
      }),
  };
}

export async function findRegions(
  rt: Runtime,
  c: RegionPack,
  photo: Photo,
  leaf: Uint8Array,
  hooks: Hooks,
) {
  const p = plan(leaf, photo.w, photo.h, c);
  const rgb = await photo.read(p.source, p.box.w, p.box.h);
  const tally = new Uint8Array(p.box.w * p.box.h),
    sum = averager(p, c.size),
    data = new Float32Array(3 * c.size * c.size);
  const total = p.tiles.length * c.models.length;
  let done = 0;
  for (const m of c.models) {
    hooks.progress(done, total);
    hooks.check();
    const session = await rt.create(m.file);
    try {
      for (const t of p.tiles) {
        await pause();
        hooks.check();
        const rgbTile = new rt.Tensor(
          "float32",
          tileInput(rgb, p, t, c.size, data),
          [1, 3, c.size, c.size],
        );
        const { logits } = await session.run({ rgb: rgbTile });
        sum.add(t, floats(logits, c.size * c.size));
        hooks.progress(++done, total);
      }
    } finally {
      await session.release();
    }
    const mask = sum.finish(m.threshold, c.minPixels);
    for (let i = 0; i < mask.length; i++) tally[i] += mask[i];
  }
  hooks.check();
  return { mask: toPhoto(tally, c.votes, p, leaf, photo.w), plan: p };
}
