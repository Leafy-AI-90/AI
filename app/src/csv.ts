export interface Scan {
  outline?: string | null;
  checked?: number | null;
  warning?: string | null;
  notice?: string | null;
  leafPixels?: number | null;
  leafVersion?: string | null;
  leafTrained?: string | null;
  leafThreshold?: number | null;
  affected?: number | null;
  tapX?: number | null;
  tapY?: number | null;
  id: string;
  time: string;
  photo: string;
  thumb: string;
  width: number;
  height: number;
  mask: string | null;
  count: number | null;
  area: number | null;
  version: string | null;
  trained: string | null;
  threshold: number | null;
}
function escape(value: string | number | null) {
  if (value === null) return "";
  let s = String(value);
  if (typeof value === "string" && /^\s*[=+@-]/.test(s)) s = "'" + s;
  return '"' + s.replace(/"/g, '""') + '"';
}
export function csv(rows: Scan[]) {
  const fields = [
    "scan_id",
    "captured_utc",
    "width_px",
    "height_px",
    "lesion_count",
    "lesion_area_px",
    "model_version",
    "trained_date",
    "threshold",
    "visible_leaf_px",
    "affected_percent",
    "leaf_version",
    "leaf_trained",
    "leaf_threshold",
    "tap_x",
    "tap_y",
    "notice",
  ];
  return (
    fields.join(",") +
    "\r\n" +
    rows
      .map((r) =>
        [
          r.id,
          r.time,
          r.width,
          r.height,
          r.count,
          r.area,
          r.version,
          r.trained,
          r.threshold,
          r.leafPixels ?? null,
          r.affected ?? null,
          r.leafVersion ?? null,
          r.leafTrained ?? null,
          r.leafThreshold ?? null,
          r.tapX ?? null,
          r.tapY ?? null,
          r.notice ?? null,
        ]
          .map(escape)
          .join(","),
      )
      .join("\r\n") +
    "\r\n"
  );
}
