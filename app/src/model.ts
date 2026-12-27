import { Directory, File, Paths } from "expo-file-system";
import {
  ImageManipulator,
  SaveFormat,
  type ImageRef,
} from "expo-image-manipulator";
import { decode } from "fast-png";
import { unzipSync, strFromU8 } from "fflate";
import type { InferenceSession } from "onnxruntime-react-native";
import { SIDE, measure, pack, stitch, tiles, pause, type Tile } from "./tiles";

export interface Metadata {
  version: string;
  trained: string;
  threshold: number;
  format: "leafy-rgb-v1";
}
export interface Model {
  meta: Metadata;
  session: InferenceSession;
}
export interface Progress {
  step: string;
  done: number;
  total: number;
}
export class Cancelled extends Error {}
export type Job = { cancelled: boolean; progress: (p: Progress) => void };

const current = new Directory(Paths.document, "model");
const previous = new Directory(Paths.document, "previous");
const staging = new Directory(Paths.document, "install");

function validate(raw: string): Metadata {
  const m = JSON.parse(raw);
  if (
    m?.format !== "leafy-rgb-v1" ||
    typeof m.version !== "string" ||
    !m.version.trim() ||
    m.version.length > 64 ||
    typeof m.trained !== "string" ||
    !/^\d{4}-\d{2}-\d{2}$/.test(m.trained) ||
    !Number.isFinite(Date.parse(m.trained)) ||
    new Date(m.trained).toISOString().slice(0, 10) !== m.trained ||
    typeof m.threshold !== "number" ||
    !(m.threshold > 0 && m.threshold < 1)
  )
    throw Error("Invalid Leafy metadata.");
  return m;
}

async function open(dir: Directory): Promise<Model> {
  const meta = validate(await new File(dir, "metadata.json").text());
  const { InferenceSession } =
    require("onnxruntime-react-native") as typeof import("onnxruntime-react-native");
  const session = await InferenceSession.create(
    new File(dir, "model.onnx").uri,
    { executionProviders: ["cpu"], intraOpNumThreads: 2 },
  );
  if (
    session.inputNames.join() !== "rgb" ||
    session.outputNames.join() !== "probability"
  ) {
    await session.release();
    throw Error("Incompatible model inputs or outputs.");
  }
  return { meta, session };
}

export async function loadModel() {
  if (!current.exists && previous.exists)
    new Directory(previous.uri).move(current);
  return current.exists ? open(current) : null;
}

// Only import the two expected files. No arbitrary path extraction from archives.
export async function installModel(file: File) {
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
  validate(strFromU8(files["metadata.json"]));
  if (staging.exists) staging.delete();
  staging.create();
  try {
    for (const name of ["model.onnx", "metadata.json"])
      new File(staging, name).write(files[name]);
    const loaded = await open(staging);
    try {
      if (previous.exists) previous.delete();
      if (current.exists) new Directory(current.uri).move(previous);
      new Directory(staging.uri).move(current);
    } catch (e) {
      if (!current.exists && previous.exists)
        new Directory(previous.uri).move(current);
      await loaded.session.release();
      throw e;
    }
    return loaded;
  } finally {
    if (staging.exists) staging.delete();
  }
}

async function readTile(ref: ImageRef, t: Tile) {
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
    return pack(pixels.data, pixels.channels, t);
  } finally {
    if (file?.exists) file.delete();
    region?.release();
    crop.release();
  }
}

export async function infer(uri: string, model: Model, job: Job) {
  const { Tensor } =
    require("onnxruntime-react-native") as typeof import("onnxruntime-react-native");
  const context = ImageManipulator.manipulate(uri);
  const check = () => {
    if (job.cancelled) throw new Cancelled();
  };
  let ref: ImageRef | undefined;
  try {
    ref = await context.renderAsync();
    const { width: w, height: h } = ref;
    const total = Math.ceil(w / SIDE) * Math.ceil(h / SIDE);
    const mask = new Uint8Array(w * h);
    let done = 0;
    for (const tile of tiles(w, h)) {
      job.progress({ done, total, step: "Analysing tiles" });
      await pause();
      check();
      const rgb = new Tensor("float32", await readTile(ref, tile), [
        1,
        3,
        SIDE,
        SIDE,
      ]);
      check();
      // ORT runs on the native module queue. Yield between tiles for UI and cancellation.
      const { probability } = await model.session.run({ rgb });
      check();
      if (
        probability?.dims.join() !== "1,1,256,256" ||
        probability.type !== "float32" ||
        !(probability.data instanceof Float32Array)
      )
        throw Error("Wrong output shape or type.");
      stitch(mask, w, tile, probability.data, model.meta.threshold);
      done++;
    }
    job.progress({ done, total, step: "Counting lesions" });
    return await measure(mask, w, h, check);
  } finally {
    ref?.release();
    context.release();
  }
}
