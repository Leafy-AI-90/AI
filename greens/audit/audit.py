"""Inspect the exact release in place, producing new evidence outside the ZIP."""

import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import duplicates
import numpy as np
import plant_pairs
import shapely
from PIL import Image, ImageDraw
from PIL import __version__ as pillow

HERE = Path(__file__).resolve().parent
HASH = "0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160"
PREFIX = "Bok_Choy_Dataset/"
REFERENCE = {
    "train": {
        "bokchoy": 288,
        "bokchoy_root": 156,
        "bokchoy_yellow": 125,
        "bokchoy_yellow_root": 156,
    },
    "val": {
        "bokchoy": 73,
        "bokchoy_root": 39,
        "bokchoy_yellow": 32,
        "bokchoy_yellow_root": 40,
    },
}


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, rows, keys=None):
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def archive_checks(z):
    names = [p.filename for p in z.infolist() if not p.is_dir()]
    check(len(names) == len(set(names)), "duplicate ZIP member")
    spec = PREFIX + "checksums.sha256"
    records = []
    for line in z.read(spec).decode().splitlines():
        expected, path = line.split(maxsplit=1)
        b = z.read(PREFIX + path)  # zipfile verifies CRC on a full read
        actual = sha(b)
        normalized_match = ""
        if actual != expected:
            lf = b.replace(b"\r\n", b"\n")
            candidates = {
                "LF": lf,
                "no_final_newline": b.rstrip(b"\r\n"),
                "LF_no_final_newline": lf.rstrip(b"\n"),
            }
            normalized_match = next(
                (k for k, v in candidates.items() if sha(v) == expected), "none"
            )
        records.append(
            {
                "path": path,
                "size": len(b),
                "published": expected,
                "sha256": actual,
                "status": "match" if expected == actual else "mismatch",
                "line_endings_test": normalized_match,
            }
        )
    check(
        len(records) == len(names) - 1
        and {PREFIX + r["path"] for r in records} == set(names) - {spec},
        "incomplete internal manifest",
    )
    return records


def inspect(z, sample, split):
    key = sample["id"]
    check(
        sample["image"] == f"images/{key}.jpg"
        and sample["label"] == f"labels/{key}.json",
        key,
    )
    jpg = z.read(PREFIX + sample["image"])
    raw = z.read(PREFIX + sample["label"])
    src = json.loads(raw)
    check(src["version"] == "v4.0.0-beta.1" and src["imagePath"] == key + ".jpg", key)
    with Image.open(io.BytesIO(jpg)) as im:
        check(im.format == "JPEG" and im.mode == "RGB", key)
        check(im.getexif().get(274, 1) == 1, key)
        im.load()
        w, h = im.size
        check((w, h) == (src["imageWidth"], src["imageHeight"]) == (1624, 1240), key)
        groups = defaultdict(dict)
        for shape in src["shapes"]:
            kind = shape["shape_type"]
            group = groups[shape["group_id"]]
            check(kind in ("polygon", "line", "rectangle") and kind not in group, key)
            group[kind] = shape
        check(groups, key)
        polygons = []
        mask = Image.new("L", im.size)
        raster = ImageDraw.Draw(mask)
        total = 0
        for n, s in enumerate(
            (x for x in src["shapes"] if x["shape_type"] == "polygon"), 1
        ):
            group = groups[s["group_id"]]
            check(group["rectangle"]["label"] == s["label"], key)
            check("line" not in group or group["line"]["label"] == "direction", key)
            xy = np.asarray(s["points"], dtype=np.float64)
            check(len(xy) >= 3 and xy.shape[1] == 2 and np.isfinite(xy).all(), key)
            check(xy.min() >= 0 and (xy <= [w, h]).all() and xy.max() > 1, key)
            poly = shapely.Polygon(xy)
            check(poly.area > 0, key)
            pts = xy.flatten().tolist()
            raster.polygon(pts, fill=1)
            one = Image.new("L", im.size)
            ImageDraw.Draw(one).polygon(pts, fill=1)
            area = one.histogram()[1]
            total += area
            check(area > 0, key)
            polygons.append(
                {
                    "photo_id": key,
                    "split": split,
                    "instance": n,
                    "group_id": s["group_id"],
                    "category": s["label"],
                    "direction": int("line" in group),
                    "vertices": len(xy),
                    "x_min": poly.bounds[0],
                    "y_min": poly.bounds[1],
                    "x_max": poly.bounds[2],
                    "y_max": poly.bounds[3],
                    "on_outer_edge": int(((xy == 0) | (xy == [w, h])).any()),
                    "at_width_height": int((xy == [w, h]).any()),
                    "valid": int(poly.is_valid),
                    "validity": shapely.is_valid_reason(poly),
                    "filled_pixels": area,
                }
            )
        check(len(polygons) == len(groups), key)
        pixels = mask.histogram()[1]
        scaled = mask.resize((256, 256), Image.Resampling.NEAREST)
        n256 = scaled.histogram()[1]
        check(0 < n256 < 256**2, key)
        record = {
            "photo_id": key,
            "split": split,
            "width": w,
            "height": h,
            "instances": len(polygons),
            "invalid": sum(1 - r["valid"] for r in polygons),
            "at_width_height": sum(r["at_width_height"] for r in polygons),
            "mask_pixels": pixels,
            "repeated_pixels": total - pixels,
            "mask_pixels_256": n256,
            "mask_sha256_256": sha(scaled.tobytes()),
            "file_sha256": sha(jpg),
            "rgb_sha256": sha(im.tobytes()),
            "label_sha256": sha(raw),
        }
        return (
            record,
            polygons,
            duplicates.fingerprint(im),
            plant_pairs.features(im, mask),
        )


def run(source, out):
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    check(digest == HASH, "Unexpected archive. Verify version and download.")
    out.mkdir(parents=True, exist_ok=False)
    plant_pairs.init()
    with zipfile.ZipFile(source) as z:
        ledger = archive_checks(z)
        save(out / "checksums.csv", ledger)
        info = json.loads(z.read(PREFIX + "dataset_info.json"))
        photos, polygons, thumbs, data = [], [], [], []
        for split, n0, count in [("train", 1, 460), ("val", 461, 115)]:
            source_split = json.loads(z.read(PREFIX + split + ".json"))
            rows = source_split["samples"]
            check(
                source_split["split"] == split
                and source_split["num_samples"] == count == len(rows),
                split,
            )
            check(
                [r["id"] for r in rows]
                == [f"hik_{k:04d}" for k in range(n0, n0 + count)],
                split,
            )
            for sample in rows:
                record, plants, thumb, local = inspect(z, sample, split)
                photos.append(record)
                polygons.extend(plants)
                thumbs.append(thumb)
                data.append(local)
                if len(photos) % 100 == 0:
                    print(len(photos), "photos checked", flush=True)
        totals = {
            s: Counter(r["category"] for r in polygons if r["split"] == s)
            for s in REFERENCE
        }
        check(totals == REFERENCE, "Metadata class totals")
        check(
            len(photos) == info["num_images"]
            and len(polygons) == info["num_instances"],
            "Release totals",
        )
        check(
            sum(r["direction"] for r in polygons)
            == info["annotation"]["instances_with_valid_direction"],
            "Direction count",
        )
        links, stats = duplicates.audit(photos, thumbs)
        save(out / "photos.csv", photos)
        save(out / "polygons.csv", polygons)
        save(out / "similarity.csv", links, duplicates.COLUMNS)
        points = []
        hits = plant_pairs.screen(photos, data, points)
        save(out / "plant_pairs.csv", hits, plant_pairs.COLUMNS)
        save(out / "inliers.csv", points, ["left", "right", "x1", "y1", "x2", "y2"])
        checks = {
            "archive": source.name,
            "sha256": digest,
            "bytes": source.stat().st_size,
            "software": {
                "python": sys.version.split()[0],
                "pillow": pillow,
                "numpy": np.__version__,
                "shapely": shapely.__version__,
                "opencv": cv2.__version__,
            },
            "zip_entries": len(z.infolist()),
            "regular_files": len(ledger) + 1,
            "checksums": Counter(r["status"] for r in ledger),
            "line_ending_recoveries": sum(
                r["line_endings_test"] not in ("", "none") for r in ledger
            ),
            "photos": Counter(r["split"] for r in photos),
            "polygons": totals,
            "vertices": sum(p["vertices"] for p in polygons),
            "direction_lines": sum(p["direction"] for p in polygons),
            "count_per_photo": Counter(p["instances"] for p in photos),
            "invalid": Counter(p["split"] for p in polygons if not p["valid"]),
            "on_outer_edge": Counter(
                p["split"] for p in polygons if p["on_outer_edge"]
            ),
            "at_width_height": Counter(
                p["split"] for p in polygons if p["at_width_height"]
            ),
            "overlapping": Counter(r["split"] for r in photos if r["repeated_pixels"]),
            "union_pixels_256": {
                s: sum(r["mask_pixels_256"] for r in photos if r["split"] == s)
                for s in REFERENCE
            },
            "thumbnail_audit": stats,
            "plant_features": sum(len(p) for p, _ in data),
            "flagged_plant_pairs": sum(r["flag"] for r in hits),
            "flagged_cross_split": sum(r["flag"] and r["cross_split"] for r in hits),
        }
        encoded = json.dumps(checks, indent=2, sort_keys=True)
        (out / "summary.json").write_text(encoded + "\n", encoding="utf-8")
        print(encoded, flush=True)
        from review import aligned_pairs, draw_review

        draw_review(z, out, photos, polygons, links, hits)
        aligned_pairs(z, out, hits, points)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--zip", type=Path, default=HERE.parent / "data/raw/Bok_Choy_Dataset.zip"
    )
    parser.add_argument("--out", type=Path, default=HERE / "evidence")
    args = parser.parse_args()
    run(args.zip, args.out)
