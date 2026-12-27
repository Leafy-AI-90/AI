import { Directory, File, Paths } from "expo-file-system";
import { manipulateAsync, SaveFormat } from "expo-image-manipulator";
import { openDatabaseAsync } from "expo-sqlite";
import * as Sharing from "expo-sharing";
import { type Scan, csv } from "./csv";
import { type Model, type Job, infer, Cancelled } from "./model";

const dir = new Directory(Paths.document, "scans");
export const photoFile = (name: string) => new File(dir, name);
const db = (async () => {
  if (!dir.exists) dir.create();
  const conn = await openDatabaseAsync("leafy.db");
  await conn.execAsync(`CREATE TABLE IF NOT EXISTS scans (
 id TEXT PRIMARY KEY NOT NULL,time TEXT NOT NULL,photo TEXT NOT NULL,thumb TEXT NOT NULL,
 width INTEGER NOT NULL,height INTEGER NOT NULL,mask TEXT,count INTEGER,area INTEGER,
 version TEXT,trained TEXT,threshold REAL)`);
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
  job: Job,
): Promise<Scan> {
  const { png, count, area } = await infer(
    photoFile(scan.photo).uri,
    model,
    job,
  );
  if (job.cancelled) throw new Cancelled();
  const mask = scan.id + "-" + Date.now() + "-mask.png";
  const { version, trained, threshold } = model.meta;
  try {
    photoFile(mask).write(png);
    await (
      await db
    ).runAsync(
      "UPDATE scans SET mask=?,count=?,area=?,version=?,trained=?,threshold=? WHERE id=?",
      mask,
      count,
      area,
      version,
      trained,
      threshold,
      scan.id,
    );
  } catch (e) {
    erase(mask);
    throw e;
  }
  erase(scan.mask);
  return { ...scan, mask, count, area, version, trained, threshold };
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
