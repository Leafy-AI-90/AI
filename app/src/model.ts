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
import { entries, extract, type Source } from "./zip";
import {
  graphs,
  knownPack,
  parsePack,
  type LeafPack,
  type PackMeta,
  type RegionPack,
} from "./pack";
import {
  findRegions,
  leafEngine,
  type Hooks,
  type Photo,
  type Region,
  type Runtime,
} from "./engine";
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
// Single graphs stay loaded, as before. Packages load each graph when needed.
export interface Single {
  meta: Config;
  session: InferenceSession;
}
export interface LeafPackage {
  meta: LeafPack;
  engine: ReturnType<typeof leafEngine>;
}
export interface RegionPackage {
  meta: RegionPack;
  runtime: Runtime;
}
export type Model = Single | LeafPackage | RegionPackage;
export type Models = Record<Role, Model | null>;
// Frees everything a model holds. Packages reload their graphs on next use.
export async function release(model: Model | null) {
  if (model && "session" in model) await model.session.release();
  else if (model && "engine" in model) await model.engine.release();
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
function runtime(dir: Directory): Runtime {
  const ort =
    require("onnxruntime-react-native") as typeof import("onnxruntime-react-native");
  return {
    Tensor: ort.Tensor,
    create: (name) =>
      ort.InferenceSession.create(new File(dir, name).uri, {
        executionProviders: ["cpu"],
        intraOpNumThreads: 2,
      }),
  };
}
const isPack = (raw: string) => JSON.parse(raw)?.format === "leafy-rgb-v3";
function openPack(dir: Directory, meta: PackMeta): Model {
  // Graphs were loaded once during import. Check files without using memory.
  const sizes = JSON.parse(new File(dir, "files.json").textSync());
  for (const name of graphs(meta)) {
    const file = new File(dir, name);
    if (!file.exists || !file.size || file.size !== sizes[name])
      throw Error("Incomplete model package");
  }
  const rt = runtime(dir);
  return meta.role === "leaf"
    ? { meta, engine: leafEngine(rt, meta) }
    : { meta, runtime: rt };
}
async function open(dir: Directory, role: Role): Promise<Model> {
  const raw = await new File(dir, "metadata.json").text();
  if (isPack(raw)) return openPack(dir, parsePack(raw, role));
  const meta = parseConfig(raw, role);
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
  const handle = file.open();
  try {
    const source: Source = {
      size: file.size ?? 0,
      read: (offset, length) => {
        handle.offset = offset;
        return handle.readBytes(length);
      },
    };
    const plan = await readPack(source, role);
    if (plan) return await installPack(source, plan, role);
  } finally {
    handle.close();
  }
  return installSingle(file, role);
}
async function readPack(source: Source, role: Role) {
  if (source.size < 22) return null;
  const list = entries(source);
  const info = list.find((e) => e.name === "metadata.json");
  let raw: string | null = null;
  if (info) {
    if (info.size > 16384) throw Error("Incompatible model metadata");
    const parts: Uint8Array[] = [];
    await extract(source, info, (c) => void parts.push(c.slice()));
    raw = parts.map((c) => strFromU8(c)).join("");
    if (!isPack(raw)) return null;
  } else
    raw = knownPack(
      list.map((e) => e.name),
      role,
    );
  if (!raw) return null;
  const meta = parsePack(raw, role);
  const files = graphs(meta).map((name) => {
    const entry = list.find((e) => e.name === name);
    if (!entry || !entry.size || entry.size > PACK_LIMIT)
      throw Error("Model package is missing " + name);
    return entry;
  });
  return { raw, meta, files };
}
const PACK_LIMIT = 256 * 1024 * 1024;
export class StorageError extends Error {}
async function installPack(
  source: Source,
  { raw, meta, files }: NonNullable<Awaited<ReturnType<typeof readPack>>>,
  role: Role,
) {
  const { staging } = paths(role);
  if (staging.exists) staging.delete();
  const total = files.reduce((n, f) => n + f.size, 0);
  if (total > PACK_LIMIT) throw Error("Model package is too large");
  if (Paths.availableDiskSpace < total + 64 * 1024 * 1024)
    throw new StorageError(
      "Free at least " + Math.ceil(total / 1e6 + 64) + " MB, then try again.",
    );
  staging.create();
  try {
    const sizes: Record<string, number> = {};
    for (const entry of files) {
      const out = new File(staging, entry.name);
      out.create();
      const handle = out.open();
      try {
        await extract(source, entry, (chunk) => handle.writeBytes(chunk));
      } finally {
        handle.close();
      }
      sizes[entry.name] = entry.size;
    }
    new File(staging, "metadata.json").write(raw);
    new File(staging, "files.json").write(JSON.stringify(sizes));
    // Load each graph once, one at a time, before replacing a working model.
    const rt = runtime(staging);
    for (const name of graphs(meta)) {
      const session = await rt.create(name);
      const [inputs, outputs] =
        meta.role === "lesion"
          ? [["rgb"], ["logits"]]
          : name === meta.encoder
            ? [["rgb"], ["embedding"]]
            : [
                ["embedding", "xy"],
                ["masks", "scores"],
              ];
      const ok =
        session.inputNames.length === inputs.length &&
        inputs.every((n) => session.inputNames.includes(n)) &&
        outputs.every((n) => session.outputNames.includes(n));
      await session.release();
      if (!ok) throw Error("Incompatible model inputs or outputs.");
    }
    return await promote(slots(role));
  } finally {
    if (staging.exists) staging.delete();
  }
}
async function installSingle(file: File, role: Role) {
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
    await release(await open(staging, role));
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

async function withPhoto<T>(
  uri: string,
  w: number,
  h: number,
  run: (photo: Photo) => Promise<T>,
) {
  const photo = (read: Photo["read"]): Photo => ({ key: uri, w, h, read });
  if (pixels) {
    const native = pixels;
    const source = await native.open(uri);
    try {
      if (source.width !== w || source.height !== h)
        throw Error("Unexpected photo dimensions");
      return await run(
        photo(async (r, ow, oh) =>
          toByteArray(await native.read(source.id, r.x, r.y, r.w, r.h, ow, oh)),
        ),
      );
    } finally {
      await native.close(source.id);
    }
  }
  return run(
    photo(async (r: Region, ow, oh) => {
      const context = ImageManipulator.manipulate(uri)
        .crop({ originX: r.x, originY: r.y, width: r.w, height: r.h })
        .resize({ width: ow, height: oh });
      let image: ImageRef | undefined, file: File | undefined;
      try {
        image = await context.renderAsync();
        file = new File(
          (await image.saveAsync({ format: SaveFormat.PNG })).uri,
        );
        const p = decode(await file.bytes());
        if (
          p.width !== ow ||
          p.height !== oh ||
          p.depth !== 8 ||
          p.channels < 3
        )
          throw Error("Cannot read this image as RGB.");
        const rgb = new Uint8Array(ow * oh * 3);
        for (let i = 0; i < ow * oh; i++)
          for (let c = 0; c < 3; c++)
            rgb[3 * i + c] = p.data[i * p.channels + c];
        return rgb;
      } finally {
        if (file?.exists) file.delete();
        image?.release();
        context.release();
      }
    }),
  );
}
// Finds the leaf under a tap with whichever leaf model is installed.
export async function inferLeaf(
  uri: string,
  model: Model,
  job: Job,
  w: number,
  h: number,
  tap: Point,
  corrections: Prompt[] = [],
) {
  if ("session" in model) return infer(uri, model, job, w, h, tap, corrections);
  if (!("engine" in model)) throw Error("Expected a leaf model");
  return withPhoto(uri, w, h, (photo) =>
    model.engine.select(photo, tap, hooks(job, "Finding leaf")),
  );
}
// Finds marked pixels. Packages search only the confirmed leaf.
export async function inferRegions(
  uri: string,
  model: Model,
  job: Job,
  w: number,
  h: number,
  leaf: Uint8Array,
) {
  if ("session" in model)
    return { mask: await infer(uri, model, job, w, h), pale: false };
  if (!("runtime" in model)) throw Error("Expected a lesion model");
  return withPhoto(uri, w, h, async (photo) => {
    const found = await findRegions(
      model.runtime,
      model.meta,
      photo,
      leaf,
      hooks(job, "Checking leaf"),
    );
    return { mask: found.mask, pale: found.pale };
  });
}
function hooks(job: Job, step: string): Hooks {
  return {
    check: () => {
      if (job.cancelled) throw new Cancelled();
    },
    progress: (done, total) => job.progress({ step, done, total }),
  };
}

export async function infer(
  uri: string,
  model: Single,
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
