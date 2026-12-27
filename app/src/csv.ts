export interface Scan {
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
        ]
          .map(escape)
          .join(","),
      )
      .join("\r\n") +
    "\r\n"
  );
}
