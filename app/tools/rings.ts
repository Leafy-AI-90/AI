// Rebuild the scanner's light and glass texture with Node 22.18+.
// Run from app/ with node --experimental-strip-types tools/rings.ts
import { writeFileSync } from "node:fs";
import { encode } from "fast-png";

const side = 800;
const data = new Uint8ClampedArray(side * side * 4);
const sq = (x: number) => x * x;
const falloff = (x: number) => Math.exp(-x * x);
let seed = 29;
const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
for (let i = 0; i < side * side; i++) {
  const x = (((i % side) + 0.5) * 2) / side - 1;
  const y = ((Math.floor(i / side) + 0.5) * 2) / side - 1;
  const r = Math.hypot(x, y);
  const facing = (0.46 * x - 0.89 * y) / (r || 1);
  const light = Math.pow(0.5 + 0.5 * facing, 5);
  const dark = Math.pow(0.5 - 0.5 * facing, 7);
  let neutral = 0,
    green = 0;
  for (const radius of [0.926, 0.79, 0.665]) {
    const d = r - radius;
    if (d < 0) {
      neutral = 4 + 13 * Math.exp(d * 32) + 3 * falloff((d + 0.03) / 0.05);
      green = 0.017 * falloff(d / 0.045);
    }
    neutral += 12 * falloff(d / 0.004) + 3 * falloff(d / 0.01);
  }
  const d = r - 0.54;
  if (d > 0) {
    green +=
      light * (0.93 * Math.exp(-d * 13) + 0.24 * Math.exp(-d * 4)) +
      0.12 * Math.exp(-d * 28);
    neutral += 38 * light * Math.exp(-d * 24);
  } else {
    // The shadow is offset so that only the upper arc catches the light.
    const surface = Math.hypot(x + 0.081, y - 0.144);
    const band = Math.max(0, (surface - 0.43) / 0.27);
    green =
      0.94 * sq(band) +
      0.32 * light * Math.exp(d * 19) +
      0.09 * Math.exp(d * 50);
    neutral = 1 + green * 14 + dark * 21 * Math.exp(d * 40);
  }
  green += 0.46 * light * falloff(d / 0.014);
  neutral +=
    (9 + 140 * light + 72 * dark) * falloff(d / 0.0045) +
    light * 55 * falloff(d / 0.019);
  neutral += dark * 28 * falloff(d / 0.009);
  const grain = (random() - 0.5) * Math.min(4, green * 7);
  const a = Math.min(1, Math.max(0, (1 - r) / 0.12));
  data[4 * i] = neutral + grain + green * 6 + sq(green) * 22;
  data[4 * i + 1] = neutral + grain + green * 191;
  data[4 * i + 2] = neutral + grain + green * 88 + sq(green) * 13;
  data[4 * i + 3] = 255 * a;
}
writeFileSync(
  "assets/rings.png",
  encode({
    width: side,
    height: side,
    channels: 4,
    data: new Uint8Array(data.buffer),
  }),
);
