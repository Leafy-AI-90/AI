"""Generate compact visual review sheets directly from the released photographs."""

import csv
import json
from collections import defaultdict
from io import BytesIO

from PIL import Image, ImageDraw, ImageFont

PREFIX = "Bok_Choy_Dataset/"
FONT = ImageFont.load_default(size=15)
LABEL = "#173A38"
PAPER = "#F3F6F2"
ROSE = "#FF6F9C"
CYAN = "#5DFFE6"
YELLOW = "#FFDD52"


def photo(z, key, w, overlay=False):
    im = Image.open(BytesIO(z.read(PREFIX + "images/" + key + ".jpg")))
    k = w / im.width
    out = im.resize((w, round(im.height * k)), Image.Resampling.LANCZOS)
    if overlay:
        d = ImageDraw.Draw(out)
        meta = json.loads(z.read(PREFIX + "labels/" + key + ".json"))
        for s in meta["shapes"]:
            if s["shape_type"] != "polygon":
                continue
            xy = [(round(x * k), round(y * k)) for x, y in s["points"]]
            ink = [CYAN, YELLOW, ROSE, "#EFE4FF", "#FAFFFC"][(s["group_id"] - 1) % 5]
            d.line(xy + xy[:1], fill=ink, width=2, joint="curve")
    return out


def grid(z, out, tag, entries, cols=3, w=396, overlay=True):
    h = round(w * 1240 / 1624)
    gap = 12
    tile_height = h + gap + 25
    for page, start in enumerate(range(0, len(entries), cols * 4), 1):
        batch = entries[start : start + cols * 4]
        rows = (len(batch) + cols - 1) // cols
        sheet = Image.new(
            "RGB", ((w + gap) * cols + gap, tile_height * rows + gap), PAPER
        )
        d = ImageDraw.Draw(sheet)
        for j, (key, label) in enumerate(batch):
            x = gap + (w + gap) * (j % cols)
            y = gap + tile_height * (j // cols)
            d.text((x, y), key + "   " + label, font=FONT, fill=LABEL)
            sheet.paste(photo(z, key, w, overlay), (x, y + 25))
        sheet.save(out / f"{tag}_{page:02}.jpg", quality=92, subsampling=0)


def groups(photos, hits, out):
    # Only edges passing the independent foreground screen define this graph.
    # Neither this graph nor the coarse thumbnail graph modifies the source split.
    nodes = {p["photo_id"]: p["split"] for p in photos}
    graph = defaultdict(set)
    for hit in hits:
        if hit["flag"]:
            x, y = hit["left"], hit["right"]
            graph[x].add(y)
            graph[y].add(x)
    seen = set()
    with (out / "plant_groups.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "photo_id",
                "split",
                "component",
                "size",
                "train",
                "val",
                "mixed",
                "sensitivity_val",
            ]
        )
        for key in sorted(nodes):
            if key in seen:
                continue
            stack, found = [key], set()
            while stack:
                p = stack.pop()
                if p not in found:
                    found.add(p)
                    stack.extend(graph[p])
            seen.update(found)
            train = sum(nodes[p] == "train" for p in found)
            val = len(found) - train
            for p in sorted(found):
                w.writerow(
                    [
                        p,
                        nodes[p],
                        key,
                        len(found),
                        train,
                        val,
                        int(train > 0 and val > 0),
                        int(not train and nodes[p] == "val"),
                    ]
                )


def draw_review(z, out, photos, polygons, links, hits):
    groups(photos, hits, out)
    gallery = out / "review"
    gallery.mkdir(exist_ok=True)
    for tag, selected in [
        ("invalid", [r for r in photos if r["invalid"]]),
        ("outer_limit", [r for r in photos if r["at_width_height"]]),
        (
            "sample",
            [
                photos[i - 1]
                for i in (1, 57, 125, 182, 240, 296, 369, 439, 461, 499, 533, 575)
            ],
        ),
    ]:
        grid(
            z,
            gallery,
            tag,
            [
                (r["photo_id"], f"{r['split']}   {r['instances']} plant(s)")
                for r in selected
            ],
        )
    for tag, pairs in [
        ("thumbnail", links[:4]),
        ("cross_split", [p for p in hits if p["flag"] and p["cross_split"]]),
        ("within_split", [p for p in hits if p["flag"] and not p["cross_split"]]),
    ]:
        entries = []
        for i, p in enumerate(pairs, 1):
            entries.append((p["left"], f"{p['left_split']}   Pair {i:02d}"))
            text = (
                "r = " + p["max_r"]
                if tag == "thumbnail"
                else str(p["inliers"]) + " aligned points"
            )
            entries.append((p["right"], f"{p['right_split']}   {text}"))
        if tag == "within_split":
            grid(z, gallery, tag, entries, cols=4, w=300, overlay=False)
        else:
            grid(z, gallery, tag, entries, cols=2, w=420, overlay=False)


def aligned_pairs(z, out, hits, points):
    """Draw paired points at original detector scale with duplicate inliers suppressed."""
    atlas = out / "review" / "alignment"
    atlas.mkdir(exist_ok=True)
    for hit in hits:
        if not hit["flag"] or not hit["cross_split"]:
            continue
        x, y = hit["left"], hit["right"]
        pairs = [p for p in points if p["left"] == x and p["right"] == y]
        if len(pairs) != hit["inliers"]:
            raise ValueError((x, y))
        plate = Image.new("RGB", (1660, 687), PAPER)
        d = ImageDraw.Draw(plate)
        for off, key, label in [(12, x, "Train"), (836, y, "Validation")]:
            d.text((off, 12), label + "   " + key, font=FONT, fill=LABEL)
            plate.paste(photo(z, key, 812), (off, 38))
        d.text(
            (12, 664),
            f"{len(pairs)} aligned pairs   |   rotation {hit['rotation']} degrees   |   scale {hit['scale']}",
            font=FONT,
            fill=LABEL,
        )
        for i, p in enumerate(pairs):
            x1, y1 = round(p["x1"]) + 12, round(p["y1"]) + 38
            x2, y2 = round(p["x2"]) + 836, round(p["y2"]) + 38
            color = [CYAN, YELLOW, ROSE][i % 3]
            d.line((x1, y1, x2, y2), fill=color, width=1)
            for u, v in ((x1, y1), (x2, y2)):
                d.ellipse((u - 4, v - 4, u + 4, v + 4), fill=color, outline="black")
        plate.save(atlas / f"{x}_{y}.jpg", quality=92, subsampling=0)
