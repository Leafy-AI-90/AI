export interface SlotOps<T> {
  exists: (slot: string) => boolean;
  remove: (slot: string) => void;
  rename: (from: string, to: string) => Promise<void>;
  load: (slot: string) => Promise<T>;
}
// A power loss can leave only previous, or both current and previous.
export async function recover<T>(ops: SlotOps<T>) {
  if (ops.exists("current")) {
    try {
      return await ops.load("current");
    } catch (error) {
      if (!ops.exists("previous")) throw error;
    }
  }
  if (!ops.exists("previous")) return null;
  const backup = await ops.load("previous");
  if (ops.exists("current")) ops.remove("current");
  await ops.rename("previous", "current");
  return backup;
}
export async function promote<T>(ops: SlotOps<T>) {
  if (ops.exists("current")) {
    if (ops.exists("previous")) ops.remove("previous");
    await ops.rename("current", "previous");
  }
  try {
    await ops.rename("staging", "current");
    return await ops.load("current");
  } catch (e) {
    if (ops.exists("current")) ops.remove("current");
    if (ops.exists("previous")) await ops.rename("previous", "current");
    throw e;
  }
}
export function quality(rgb: Uint8Array, w: number, h: number) {
  const l = new Uint8Array(w * h);
  let dark = 0,
    light = 0,
    energy = 0;
  for (let i = 0; i < l.length; i++) {
    const v = (l[i] =
      (77 * rgb[i * 3] + 150 * rgb[i * 3 + 1] + 29 * rgb[i * 3 + 2]) >> 8);
    if (v <= 12) dark++;
    if (v >= 245) light++;
  }
  for (let i = w + 1; i < l.length - w - 1; i++)
    if (i % w && i % w !== w - 1)
      energy += (4 * l[i] - l[i - 1] - l[i + 1] - l[i - w] - l[i + w]) ** 2;
  const sharpness = energy / ((w - 2) * (h - 2));
  const warning =
    dark / l.length > 0.75
      ? "Too dark"
      : light / l.length > 0.75
        ? "Overexposed"
        : sharpness < 18
          ? "Image may be blurred"
          : null;
  return { sharpness, warning };
}
