"""Regenerate list and local annotation page from the frozen decision audit."""
import csv
import hashlib
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageOps

OUT = Path(__file__).resolve().parent
DEC = OUT.parent / "Decisions"
SRC = OUT.parents[1] / "22_FP_Review"
REL = "../../22_FP_Review/"


def write(name, content):
    path = OUT / name
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"Existing file differs: {name}")
    elif "--check" in sys.argv:
        raise FileNotFoundError(path)
    else:
        with path.open("xb") as stream:
            stream.write(content)


def table(name, rows):
    stream = io.StringIO(newline="")
    w = csv.DictWriter(stream, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    write(name, stream.getvalue().encode("utf-8-sig"))


def contour(mask, area):
    with Image.open(mask) as im:
        assert im.size == (128, 128)
        pixels = {(x, y) for x in range(128) for y in range(128) if im.getpixel((x, y))}
    assert len(pixels) == int(area)
    segments = []
    for x, y in sorted(pixels):
        for dx, dy, x0, y0, x1, y1 in [
            (-1, 0, x, y, x, y+1), (1, 0, x+1, y, x+1, y+1),
            (0, -1, x, y, x+1, y), (0, 1, x, y+1, x+1, y+1)]:
            if (x+dx, y+dy) not in pixels:
                segments.append([x0, y0, x1, y1])
    return segments


def build():
    subprocess.run([sys.executable, "-B", str(DEC / "verify.py")], check=True, stdout=subprocess.DEVNULL)
    with (SRC.parent / "21_Joint_Challenge/Supplement/photos.csv").open(encoding="utf-8-sig", newline="") as stream:
        rgb = {r["id"]: r["rgb_sha"] for r in csv.DictReader(stream) if r["group"] == "screen"}
    verified = json.loads((DEC / "verification.json").read_text())
    with (DEC / "regions.csv").open(encoding="utf-8-sig", newline="") as stream:
        selected = [r for r in csv.DictReader(stream) if r["decision"] in ("hold", "reject_fp")]
    selected.sort(key=lambda r: (r["decision"] != "hold", r["region_id"]))
    assert Counter(r["decision"] for r in selected) == {"hold": 8, "reject_fp": 84}
    assert len({r["region_id"] for r in selected}) == 92
    if "--check" not in sys.argv:
        (OUT / "Crops").mkdir(exist_ok=True)
    rows, records, photos = [], [], []
    for i, r in enumerate(selected, 1):
        rid = r["region_id"]
        w, h, x, y, right, bottom = [int(r[k]) for k in "width height x0 y0 x1 y1".split()]
        assert 0 <= x < right <= w and 0 <= y < bottom <= h
        size = min(w, h, max(160, 3 * max(right-x, bottom-y)))
        xx = max(0, min(w-size, (x+right-size)//2))
        yy = max(0, min(h-size, (y+bottom-size)//2))
        assert xx <= x < right <= xx+size and yy <= y < bottom <= yy+size
        name = f"Crops/{rid}.png"
        png = io.BytesIO()
        with Image.open(SRC / r["image"]) as image:
            if image.getexif().get(274, 1) != 1:
                image = ImageOps.exif_transpose(image)
            assert image.size == (w, h) and hashlib.sha256(image.convert("RGB").tobytes()).hexdigest() == rgb[r["image_id"]]
            image.crop((xx, yy, xx+size, yy+size)).save(png, format="PNG")
        write(name, png.getvalue())
        rec = dict(order=i, image_id=r["image_id"], region_id=rid, decision=r["decision"],
                   review=verified["region_decision_labels"][r["decision"]],
                   annotate="Review.html#"+rid, clean_crop=name, original=REL+r["image"],
                   trigger_sheet=REL+r["sheet"], trigger_mask=REL+r["mask"],
                   width=w, height=h, trigger_x0=x, trigger_y0=y, trigger_x1=right, trigger_y1=bottom,
                   crop_x=xx, crop_y=yy, crop_size=size,
                   image_sha256=r["image_sha256"], mask_sha256=r["mask_sha256"])
        for key in ("original", "trigger_sheet", "trigger_mask", "clean_crop"):
            assert (OUT / rec[key]).is_file()
        rows.append(rec)
        records.append(dict(rec, edge=contour(SRC / r["mask"], r["area"])))
    for uid in dict.fromkeys(r["image_id"] for r in rows):
        parts = [r for r in rows if r["image_id"] == uid]
        counts = Counter(r["decision"] for r in parts)
        photos.append(dict(image_id=uid, regions=len(parts), unsure=counts["hold"],
                           possible_lesion=counts["reject_fp"], start=parts[0]["annotate"],
                           original=parts[0]["original"], region_ids=" ".join(r["region_id"] for r in parts),
                           image_sha256=parts[0]["image_sha256"]))
    assert len(photos) == 70 and sum(r["unsure"] > 0 for r in photos) == 8
    table("regions.csv", rows)
    table("photos.csv", photos)
    if "--lists" in sys.argv:
        return
    data = dict(dataset=verified["dataset"], review=verified["sha256"]["Leafy_FP_c8640083b1.json"],
                rows=records)
    tmpl = (OUT / "template.html").read_text(encoding="utf-8-sig")
    assert tmpl.count("__DATA__") == 1
    write("Review.html", tmpl.replace("__DATA__", json.dumps(data, separators=(",", ":"))).encode())
    print("Verified 92 regions, 70 originals, crops, trigger paths and HTML", hashlib.sha256((OUT / "Review.html").read_bytes()).hexdigest())


if __name__ == "__main__":
    build()

