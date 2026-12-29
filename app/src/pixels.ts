import { encode } from "fast-png";
import { NativeModules, Platform } from "react-native";
import { toByteArray } from "base64-js";
import { quality } from "./reliability";
export const pixels =
  Platform.OS === "android"
    ? (NativeModules.LeafPixels as {
        open(
          uri: string,
        ): Promise<{ id: number; width: number; height: number }>;
        read(
          id: number,
          x: number,
          y: number,
          w: number,
          h: number,
          ow: number,
          oh: number,
        ): Promise<string>;
        close(id: number): Promise<void>;
      })
    : null;
export async function inspect(uri: string, thumbnail = false) {
  if (!pixels) return null;
  const { id, width, height } = await pixels.open(uri);
  try {
    const scale = Math.min(1, 320 / Math.max(width, height));
    const w = Math.max(3, Math.round(width * scale)),
      h = Math.max(3, Math.round(height * scale));
    const sample = toByteArray(
      await pixels.read(id, 0, 0, width, height, w, h),
    );
    return {
      width,
      height,
      ...quality(sample, w, h),
      thumb: thumbnail
        ? encode({ width: w, height: h, channels: 3, data: sample })
        : null,
    };
  } finally {
    await pixels.close(id);
  }
}
