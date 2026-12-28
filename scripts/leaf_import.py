"""Convert only supplied public whole plant annotations, never infer blade edges."""

import argparse
import csv
import hashlib
import json
import zipfile
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon

FIELDS = [
    "photo_id",
    "source_dataset",
    "rotation_applied",
    "spot_number",
    "polygon",
    "n_vertices",
    "width_px",
    "height_px",
    "edge_cut",
    "lesion_type",
    "confidence",
    "note",
    "corrected_at_selfcheck",
    "species",
]
OUT = Path("leaf")


def check(p, digest):
    with open(p, "rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(p)


def row(key, src, idx, xy, w, h, species, note):
    poly = Polygon(list(zip(xy[::2], xy[1::2], strict=True)))
    if not poly.area:
        raise ValueError(key)
    x, y, u, v = poly.bounds
    return [
        key,
        src,
        0,
        idx,
        json.dumps(xy, separators=(",", ":")),
        len(xy) // 2,
        w,
        h,
        "yes" if min(x, y, w - u, h - v) <= 1 else "no",
        "",
        "",
        note + ("" if poly.is_valid else " invalid geometry"),
        "unknown",
        species,
    ]


def prepare(bok, coco, rice):
    check(bok, "0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160")
    check(coco, "f5bbb6bdffc198f782288b0320aa30d1b179384a7e6176bfdf7c8ca1a780e295")
    rows = []
    splits = []
    seen = set()
    with zipfile.ZipFile(bok) as z:

        def read(name):
            return z.read("Bok_Choy_Dataset/" + name)

        failed = []
        for line in read("checksums.sha256").decode().splitlines():
            digest, name = line.split(maxsplit=1)
            if hashlib.sha256(read(name)).hexdigest() != digest:
                failed.append(name)
        print("Internal mismatches", len(failed))
        for split, n, k in [("train", 460, 725), ("val", 115, 184)]:
            samples = json.loads(read(split + ".json"))["samples"]
            assert len(samples) == n
            start = len(rows)
            for s in samples:
                key = s["id"]
                assert key not in seen
                seen.add(key)
                splits.append([key, split])
                data = json.loads(read(s["label"]))
                with z.open("Bok_Choy_Dataset/" + s["image"]) as f:
                    w, h = Image.open(f).size
                assert (w, h) == (data["imageWidth"], data["imageHeight"])
                shapes = [a for a in data["shapes"] if a["shape_type"] == "polygon"]
                assert shapes
                for i, a in enumerate(shapes, 1):
                    rows.append(
                        row(
                            key,
                            "bokchoy",
                            i,
                            [v for p in a["points"] for v in p],
                            w,
                            h,
                            "Brassica rapa subsp. chinensis",
                            a["label"] + " whole plant",
                        )
                    )
            assert len(rows) - start == k
    if rice:
        with open(rice) as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == FIELDS
            for r in reader:
                assert r["species"] == "Oryza sativa" and int(r["n_vertices"]) >= 12
                rows.append([r[x] for x in FIELDS])
    OUT.mkdir(exist_ok=True)
    with open(OUT / "leaf_outlines_v2.csv", "w") as f:
        csv.writer(f).writerows([FIELDS, *rows])
    with open(OUT / "bok_split.csv", "w") as f:
        csv.writer(f).writerows([["photo_id", "split"], *splits])
    d = json.loads(Path(coco).read_bytes())
    images = {im["id"]: im for im in d["images"]}
    with open(OUT / "cabbage.csv", "w") as f:
        writer = csv.writer(f)
        writer.writerow(FIELDS)
        for a in d["annotations"]:
            im = images[a["image_id"]]
            for j, xy in enumerate(a["segmentation"]):
                if len(xy) < 6 or not Polygon(list(zip(xy[::2], xy[1::2]))).area:
                    continue
                writer.writerow(
                    row(
                        im["path"].lstrip("/"),
                        "cabbage",
                        a["id"],
                        xy,
                        im["width"],
                        im["height"],
                        "Brassica oleracea var. capitata",
                        f"whole plant part {j + 1}",
                    )
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["bok", "coco", "rice"]:
        p.add_argument(name, nargs="?" if name == "rice" else None)
    prepare(**vars(p.parse_args()))
