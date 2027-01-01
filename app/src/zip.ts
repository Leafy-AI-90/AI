import { Inflate } from "fflate";
import { pause } from "./tiles.ts";

// Reads one ZIP entry at a time in small chunks, so a 45 MB model never sits
// in memory twice. Supports stored and deflated entries without encryption.
export interface Source {
  size: number;
  read: (offset: number, length: number) => Uint8Array;
}
export interface Entry {
  name: string;
  size: number;
  packed: number;
  method: number;
  crc: number;
  offset: number;
}
const CHUNK = 1 << 20;
const table = Uint32Array.from({ length: 256 }, (_, n) => {
  for (let k = 0; k < 8; k++) n = n & 1 ? 0xedb88320 ^ (n >>> 1) : n >>> 1;
  return n;
});
const bad = () => Error("Unreadable ZIP file");
const view = (b: Uint8Array) =>
  new DataView(b.buffer, b.byteOffset, b.byteLength);

export function entries(source: Source): Entry[] {
  const length = Math.min(source.size, 65557);
  const tail = source.read(source.size - length, length);
  const end = view(tail);
  let at = length - 22;
  while (at >= 0 && end.getUint32(at, true) !== 0x06054b50) at--;
  if (at < 0) throw bad();
  const count = end.getUint16(at + 10, true),
    size = end.getUint32(at + 12, true),
    start = end.getUint32(at + 16, true);
  if (start + size > source.size || size > CHUNK) throw bad();
  const bytes = source.read(start, size),
    dir = view(bytes);
  const result: Entry[] = [];
  for (let i = 0, p = 0; i < count; i++) {
    if (p + 46 > size || dir.getUint32(p, true) !== 0x02014b50) throw bad();
    const name = dir.getUint16(p + 28, true);
    if (p + 46 + name > size) throw bad();
    if (dir.getUint16(p + 8, true) & 1) throw bad();
    result.push({
      // Folders are ignored. Only known file names are ever written.
      name: String.fromCharCode(...bytes.subarray(p + 46, p + 46 + name))
        .split("/")
        .pop()!,
      method: dir.getUint16(p + 10, true),
      crc: dir.getUint32(p + 16, true),
      packed: dir.getUint32(p + 20, true),
      size: dir.getUint32(p + 24, true),
      offset: dir.getUint32(p + 42, true),
    });
    p += 46 + name + dir.getUint16(p + 30, true) + dir.getUint16(p + 32, true);
  }
  return result;
}

export async function extract(
  source: Source,
  entry: Entry,
  write: (chunk: Uint8Array) => void,
) {
  if (entry.method !== 0 && entry.method !== 8) throw bad();
  const head = view(source.read(entry.offset, 30));
  if (head.getUint32(0, true) !== 0x04034b50) throw bad();
  let offset =
    entry.offset + 30 + head.getUint16(26, true) + head.getUint16(28, true);
  const stop = offset + entry.packed;
  if (stop > source.size) throw bad();
  let crc = -1,
    total = 0;
  const emit = (chunk: Uint8Array) => {
    total += chunk.length;
    if (total > entry.size) throw bad();
    for (let i = 0; i < chunk.length; i++)
      crc = table[(crc ^ chunk[i]) & 255] ^ (crc >>> 8);
    if (chunk.length) write(chunk);
  };
  const inflate = entry.method ? new Inflate(emit) : null;
  while (offset < stop) {
    // Deflated chunks are smaller because each may expand several times.
    const length = Math.min(inflate ? CHUNK / 4 : CHUNK, stop - offset);
    const chunk = source.read(offset, length);
    if (chunk.length !== length) throw bad();
    offset += length;
    if (inflate) inflate.push(chunk, offset === stop);
    else emit(chunk);
    await pause();
  }
  if (total !== entry.size || (crc ^ -1) >>> 0 !== entry.crc) throw bad();
}
