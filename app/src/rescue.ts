// Chat 92 rescue. Secondary marks are closed and filled, then a whole mark is
// added only if it stays clear of every primary mark. All maps are w by h.
export function groups(
  mask: Uint8Array,
  w: number,
  h: number,
  keep: (group: Int32Array) => boolean,
  eight: boolean,
) {
  const n = w * h,
    seen = new Uint8Array(n),
    queue = new Int32Array(n),
    out = new Uint8Array(n);
  for (let s = 0; s < n; s++) {
    if (!mask[s] || seen[s]) continue;
    queue[0] = s;
    seen[s] = 1;
    let tail = 1;
    for (let k = 0; k < tail; k++) {
      const x = queue[k] % w,
        y = (queue[k] - x) / w;
      for (let j = Math.max(0, y - 1); j <= Math.min(h - 1, y + 1); j++)
        for (let i = Math.max(0, x - 1); i <= Math.min(w - 1, x + 1); i++) {
          if (!eight && i !== x && j !== y) continue;
          const q = j * w + i;
          if (mask[q] && !seen[q]) {
            seen[q] = 1;
            queue[tail++] = q;
          }
        }
    }
    const group = queue.subarray(0, tail);
    if (keep(group)) for (const q of group) out[q] = 1;
  }
  return out;
}
// Grow (target 1) or shrink (target 0) by a round brush. Pixels beyond the
// frame are ignored, as in OpenCV.
export function spread(
  m: Uint8Array,
  w: number,
  h: number,
  r: number,
  target: 0 | 1,
) {
  const out = m.slice();
  for (let dy = -r; dy <= r; dy++) {
    const span = Math.round(Math.sqrt(r * r - dy * dy));
    for (let y = Math.max(0, -dy); y < Math.min(h, h - dy); y++)
      for (let x = 0; x < w; x++) {
        if (m[y * w + x] !== target) continue;
        const from = x;
        while (x + 1 < w && m[y * w + x + 1] === target) x++;
        const row = (y + dy) * w;
        out.fill(
          target,
          row + Math.max(0, from - span),
          row + Math.min(w - 1, x + span) + 1,
        );
      }
  }
  return out;
}
function fillHoles(m: Uint8Array, w: number, h: number) {
  const outside = groups(
    m.map((v) => 1 - v),
    w,
    h,
    (g) =>
      g.some((i) => {
        const x = i % w;
        return i < w || i >= w * (h - 1) || x === 0 || x === w - 1;
      }),
    false,
  );
  return outside.map((v) => 1 - v);
}
// Join breaks up to about 10 px, then fill enclosed holes.
export function closeMarks(m: Uint8Array, w: number, h: number) {
  return fillHoles(spread(spread(m, w, h, 5, 1), w, h, 5, 0), w, h);
}
export function addRescue(
  primary: Uint8Array,
  secondary: Uint8Array,
  w: number,
  h: number,
) {
  const zone = spread(primary, w, h, 12, 1);
  const closed = closeMarks(secondary, w, h);
  const extra = groups(closed, w, h, (g) => !g.some((i) => zone[i]), true);
  return primary.map((v, i) => v | extra[i]);
}
