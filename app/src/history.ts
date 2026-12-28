import { Directory, File, Paths } from "expo-file-system";
import { manipulateAsync, SaveFormat } from "expo-image-manipulator";
import { openDatabaseAsync } from "expo-sqlite";
import * as Sharing from "expo-sharing";
import { type Scan, csv } from "./csv";
import { type Model, type Job, infer, Cancelled } from "./model";

import { measure } from "./tiles";
import { intersect, percent, type Selection } from "./segmentation";
const dir = new Directory(Paths.document, "scans");
export const photoFile = (name: string) => new File(dir, name);
const db = (async () => {
  if (!dir.exists) dir.create();
  const conn = await openDatabaseAsync("leafy.db");
  await conn.execAsync(`CREATE TABLE IF NOT EXISTS scans (
 id TEXT PRIMARY KEY NOT NULL,time TEXT NOT NULL,photo TEXT NOT NULL,thumb TEXT NOT NULL,
 width INTEGER NOT NULL,height INTEGER NOT NULL,mask TEXT,count INTEGER,area INTEGER,
 version TEXT,trained TEXT,threshold REAL)`);
  const columns = await conn.getAllAsync<{ name: string }>(
    "PRAGMA table_info(scans)",
  );
  for (const [name, type] of Object.entries({
    leafPixels: "INTEGER",
    leafVersion: "TEXT",
    leafTrained: "TEXT",
    leafThreshold: "REAL",
    affected: "REAL",
    tapX: "INTEGER",
    tapY: "INTEGER",
  })) {
    if (!columns.some((c) => c.name === name))
      await conn.execAsync(`ALTER TABLE scans ADD COLUMN ${name} ${type}`);
  }
  return conn;
})();
export async function history() {
  return (await db).getAllAsync<Scan>("SELECT * FROM scans ORDER BY time DESC");
}
function erase(name: string | null) {
  if (!name) return;
  const file = photoFile(name);
  if (file.exists) file.delete();
}
export async function remove(scan: Scan) {
  await (await db).runAsync("DELETE FROM scans WHERE id=?", scan.id);
  [scan.photo, scan.thumb, scan.mask].forEach(erase);
}
export async function savePhoto(
  uri: string,
  width: number,
  height: number,
  job: Job,
): Promise<Scan> {
  const id = Date.now().toString(36);
  const ext = new File(uri).extension.toLowerCase();
  const photo = id + (/^\.[a-z0-9]{2,5}$/.test(ext) ? ext : ".jpg"),
    thumb = id + "-small.jpg";
  const time = new Date().toISOString();
  try {
    new File(uri).copy(photoFile(photo));
    const small = await manipulateAsync(
      photoFile(photo).uri,
      [{ resize: width > height ? { width: 240 } : { height: 240 } }],
      { format: SaveFormat.JPEG, compress: 0.82 },
    );
    new File(small.uri).move(photoFile(thumb));
    if (job.cancelled) throw new Cancelled();
    await (
      await db
    ).runAsync(
      "INSERT INTO scans(id,time,photo,thumb,width,height) VALUES(?,?,?,?,?,?)",
      id,
      time,
      photo,
      thumb,
      width,
      height,
    );
    return {
      id,
      time,
      photo,
      thumb,
      width,
      height,
      mask: null,
      count: null,
      area: null,
      version: null,
      trained: null,
      threshold: null,
    };
  } catch (e) {
    erase(photo);
    erase(thumb);
    throw e;
  }
}
export async function analyse(
  scan: Scan,
  model: Model,
  leaf: Model,
  selection: Selection,
  job: Job,
): Promise<Scan> {
  const raw = await infer(
    photoFile(scan.photo).uri,
    model,
    job,
    scan.width,
    scan.height,
  );
  const { png, count, area } = await measure(
    intersect(raw, selection.mask),
    scan.width,
    scan.height,
    () => {
      if (job.cancelled) throw new Cancelled();
    },
  );
  const extra = {
    leafPixels: selection.pixels,
    affected: percent(area, selection.pixels),
    leafVersion: leaf.meta.version,
    leafTrained: leaf.meta.trained,
    leafThreshold: leaf.meta.threshold,
    tapX: selection.tap.x,
    tapY: selection.tap.y,
  };
  if (job.cancelled) throw new Cancelled();
  const mask = scan.id + "-" + Date.now() + "-mask.png";
  const { version, trained, threshold } = model.meta;
  try {
    photoFile(mask).write(png);
    await (
      await db
    ).runAsync(
      "UPDATE scans SET mask=?,count=?,area=?,version=?,trained=?,threshold=?,leafPixels=?,affected=?,leafVersion=?,leafTrained=?,leafThreshold=?,tapX=?,tapY=? WHERE id=?",
      mask,
      count,
      area,
      version,
      trained,
      threshold,
      ...Object.values(extra),
      scan.id,
    );
  } catch (e) {
    erase(mask);
    throw e;
  }
  erase(scan.mask);
  return { ...scan, ...extra, mask, count, area, version, trained, threshold };
}
export async function exportHistory() {
  const out = new File(Paths.cache, "Leafy-history.csv");
  if (!(await Sharing.isAvailableAsync()))
    throw Error("No share sheet available.");
  out.write(csv(await history()));
  await Sharing.shareAsync(out.uri, {
    mimeType: "text/csv",
    UTI: "public.comma-separated-values-text",
    dialogTitle: "Save Leafy history",
  });
}
