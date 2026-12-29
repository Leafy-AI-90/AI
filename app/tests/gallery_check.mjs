import { quality } from "../src/reliability.ts";
import { readFileSync } from "node:fs";
import assert from "node:assert/strict";
const raw = readFileSync(0),
  n = 320 * 240 * 3;
assert.ok(raw.length > 0 && raw.length % (4 * n) === 0);
const labels = ["original", "blurred", "darkened", "overexposed"];
for (let j = 0; j < 4; j++) {
  const rows = [];
  for (let i = 0; i < raw.length / (4 * n); i++)
    rows.push(
      quality(raw.subarray((4 * i + j) * n, (4 * i + j + 1) * n), 240, 320),
    );
  console.log(
    labels[j],
    rows.reduce((a, r) => {
      const key = r.warning ?? "accepted";
      a[key] = (a[key] || 0) + 1;
      return a;
    }, {}),
  );
  if (j)
    assert.ok(
      rows.every(
        (r) =>
          r.warning ===
          [null, "Image may be blurred", "Too dark", "Overexposed"][j],
      ),
    );
}
