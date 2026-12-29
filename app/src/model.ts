import { moveAsync } from "expo-file-system/legacy";
import { recover, promote, type SlotOps } from "./reliability";
import { pixels } from "./pixels";
import { toByteArray } from "base64-js";
import { clickInput, type Prompt } from "./segmentation";
import { Directory, File, Paths } from "expo-file-system";
import {
  ImageManipulator,
  SaveFormat,
  type ImageRef,
} from "expo-image-manipulator";
import { decode } from "fast-png";
import { unzipSync, strFromU8 } from "fflate";
import type { InferenceSession } from "onnxruntime-react-native";
import { pause, type Tile } from "./tiles";
import {
  accumulator,
  frame,
  prepare,
  starts,
  parseConfig,
  type Config,
  type Role,
  type Point,
} from "./segmentation";
export type Models = Record<Role, Model | null>;
export interface Model {
  meta: Config;
  session: InferenceSession;
}
export interface Progress {
  step: string;
  done: number;
  total: number;
}
export class Cancelled extends Error {}
export type Job = { cancelled: boolean; progress: (p: Progress) => void };

function paths(role: Role) {
  const folder = (name: string) =>
    new Directory(Paths.document, role === "leaf" ? "leaf-" + name : name);
  return {
    current: folder("model"),
    previous: folder("previous"),
    staging: folder("install"),
  };
}
async function open(dir: Directory, role: Role): Promise<Model> {
  const meta = parseConfig(await new File(dir, "metadata.json").text(), role);
  const { InferenceSession } =
    require("onnxruntime-react-native") as typeof import("onnxruntime-react-native");
  const session = await InferenceSession.create(
    new File(dir, "model.onnx").uri,
    { executionProviders: ["cpu"], intraOpNumThreads: 2 },
  );
  if (
    session.inputNames.length !== (meta.click ? 2 : 1) ||
    !session.inputNames.includes(meta.input) ||
    (meta.click && !session.inputNames.includes(meta.click)) ||
    !session.outputNames.includes(meta.output)
  ) {
    await session.release();
    throw Error("Incompatible model inputs or outputs.");
  }
  return { meta, session };
}

function slots(role: Role): SlotOps<Model> {
  const dirs: Record<string, Directory> = paths(role);
  return {
    exists: (k) => dirs[k].exists,
    remove: (k) => dirs[k].delete(),
    // Expo Directory.move copies only the directory entry on API 24/25.
    // Legacy moveAsync uses File.renameTo on the same private filesystem.
    rename: (a, b) => moveAsync({ from: dirs[a].uri, to: dirs[b].uri }),
    load: (k) => open(dirs[k], role),
  };
}
export async function loadModel(role: Role) {
  return recover(slots(role));
}
// Only import the two expected files. No arbitrary path extraction from archives.
export async function installModel(file: File, role: Role) {
  const { staging } = paths(role);
  const limit = 32 * 1024 * 1024;
  if (!file.size || file.size > limit)
    throw Error("Select a Leafy model ZIP under 32 MB.");
  const files = unzipSync(await file.bytes(), {
    filter: (f) =>
      f.compression === 0 &&
      f.size === f.originalSize &&
      ((f.name === "model.onnx" && f.size < limit) ||
        (f.name === "metadata.json" && f.size < 4096)),
  });
  if (!files["model.onnx"] || !files["metadata.json"])
    throw Error("Select leafy-model.zip from the exporter.");
  parseConfig(strFromU8(files["metadata.json"]), role);
  if (staging.exists) staging.delete();
  staging.create();
  try {
    for (const name of ["model.onnx", "metadata.json"])
      new File(staging, name).write(files[name]);
    const candidate = await open(staging, role);
    await candidate.session.release();
    return await promote(slots(role));
  } finally {
    if (staging.exists) staging.delete();
  }
}

async function readTile(ref: ImageRef, t: Tile, c: Config) {
  const crop = ImageManipulator.manipulate(ref).crop(t);
  let region: ImageRef | undefined, file: File | undefined;
  try {
    region = await crop.renderAsync();
    file = new File((await region.saveAsync({ format: SaveFormat.PNG })).uri);
    const pixels = decode(await file.bytes());
    if (
      pixels.width !== t.width ||
      pixels.height !== t.height ||
      pixels.depth !== 8 ||
      ![3, 4].includes(pixels.channels)
    )
      throw Error("Cannot read this image as RGB.");
    return prepare(pixels.data, pixels.channels, t.width, t.height, c);
  } finally {
    if (file?.exists) file.delete();
    region?.release();
    crop.release();
  }
}

export async function infer(
  uri: string,
  model: Model,
  job: Job,
  w: number,
  h: number,
  tap?: Point,
  corrections: Prompt[] = [],
) {
  const { Tensor } =
    require("onnxruntime-react-native") as typeof import("onnxruntime-react-native");
  const c = model.meta,
    n = c.size,
    full = c.mode === "frame";
  const context = pixels ? null : ImageManipulator.manipulate(uri);
  let source:
    | Awaited<ReturnType<NonNullable<typeof pixels>["open"]>>
    | undefined;
  const check = () => {
    if (job.cancelled) throw new Cancelled();
  };
  let ref: ImageRef | undefined;
  try {
    if (pixels) {
      source = await pixels.open(uri);
      if (source.width !== w || source.height !== h)
        throw Error("Unexpected photo dimensions");
    } else if (context) {
      if (full) context.resize({ width: n, height: n });
      ref = await context.renderAsync();
      if (ref.width !== (full ? n : w) || ref.height !== (full ? n : h))
        throw Error("Unexpected photo dimensions");
    }
    const rw = full ? n : w,
      rh = full ? n : h;
    const xs = starts(rw, c),
      ys = starts(rh, c),
      total = xs.length * ys.length;
    const sum = full ? null : accumulator(w, h, c);
    let done = 0;
    for (const y of ys)
      for (const x of xs) {
        job.progress({
          done,
          total,
          step: c.role === "leaf" ? "Finding leaf" : "Analysing lesions",
        });
        await pause();
        check();
        const width = Math.min(n, rw - x),
          height = Math.min(n, rh - y);
        const data =
          source && pixels
            ? prepare(
                toByteArray(
                  await pixels.read(
                    source.id,
                    x,
                    y,
                    full ? w : width,
                    full ? h : height,
                    width,
                    height,
                  ),
                ),
                3,
                width,
                height,
                c,
              )
            : await readTile(
                ref!,
                { originX: x, originY: y, width, height },
                c,
              );
        const feeds: Record<string, import("onnxruntime-react-native").Tensor> =
          { [c.input]: new Tensor("float32", data, [1, 3, n, n]) };
        if (c.click) {
          if (!tap) throw Error("A point is required");
          const clicks = clickInput(
            c.multiClick ? [tap, ...corrections] : [tap],
            w,
            h,
            c.multiClick,
          );
          feeds[c.click] = new Tensor("float32", clicks.data, clicks.dims);
        }
        check();
        const result = (await model.session.run(feeds, [c.output]))[c.output];
        check();
        if (
          result.type !== "float32" ||
          !(result.data instanceof Float32Array) ||
          result.dims.length !== 4 ||
          result.dims[0] !== 1 ||
          result.dims[2] !== n ||
          result.dims[3] !== n ||
          result.dims[1] < 1 ||
          (!c.instances && result.dims[1] !== 1)
        )
          throw Error("Incompatible probability output");
        if (!sum) return frame(result.data, w, h, c, tap, corrections);
        sum.add(x, y, result.data);
        done++;
      }
    check();
    return sum!.finish();
  } finally {
    ref?.release();
    context?.release();
    if (source && pixels) await pixels.close(source.id);
  }
}
