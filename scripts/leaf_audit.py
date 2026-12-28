"""Check split isolation, source counts and geometry. No image based mask edits."""

import csv
import json
from collections import Counter
from pathlib import Path

from leaf_train import groups, read
from shapely.geometry import Polygon


def audit():
    root = groups()
    rows = read("leaf/leaf_outlines_v2.csv")
    rice = [r for r in rows if r["species"] == "Oryza sativa"]
    assert Counter(r["source_dataset"] for r in rice) == {
        "ricebd": 150,
        "paddydoctor": 100,
    }
    assert Counter(r["photo_id"] for r in rice) == {
        r["photo_id"]: int(r["annotated"])
        for r in read("leaf/review.csv")
        if int(r["annotated"])
    }
    assert len({r["photo_id"] for r in rice}) == 250
    for r in rice:
        xy = json.loads(r["polygon"])
        assert len(xy) == 2 * int(r["n_vertices"]) >= 24
        p = Polygon(list(zip(xy[::2], xy[1::2], strict=True)))
        assert p.is_valid and p.area > 0
        x, y, u, v = p.bounds
        w, h = int(r["width_px"]), int(r["height_px"])
        assert min(x, y) >= 0 and u < w and v < h
        assert (r["edge_cut"] == "yes") == (min(x, y, w - u - 1, h - v - 1) == 0)
    base = read("leaf/base/split.csv")
    full = read("leaf/ablation/split.csv")
    assert base == [r for r in full if r["source"] != "cabbage"]
    assert len({r["photo_id"] for r in full}) == len(full) == 1283
    bok = {r["photo_id"]: r["split"] for r in read("leaf/bok_split.csv")}
    assert Counter(bok.values()) == {"train": 460, "val": 115}
    assert Counter(
        bok[r["photo_id"]] for r in rows if r["source_dataset"] == "bokchoy"
    ) == {"train": 725, "val": 184}
    sides = {}
    for r in full:
        k = r["photo_id"]
        if k in bok:
            assert r["split"] == bok[k]
        if r["source"] in ["ricebd", "paddydoctor"]:
            assert root(k) == r["group"]
        assert sides.setdefault(r["group"], r["split"]) == r["split"]
    for name, split in [("base", base), ("ablation", full)]:
        val = [r["photo_id"] for r in split if r["split"] == "val"]
        for path in Path("leaf", name).glob("[012].csv"):
            assert [r["photo_id"] for r in read(path)] == val
    print(Counter((r["source"], r["split"]) for r in full))
    print("Rice geometry and component isolation passed")


def diagnose():
    rows = {r["photo_id"]: r for r in read("leaf/leaf_outlines_v2.csv")}
    with open("leaf/diagnostics.csv", "w") as f:
        out = csv.writer(f)
        out.writerow(
            ["run", "seed", "source", "subset", "images", "tp", "fp", "fn", "IoU"]
        )
        for tag in ["base", "ablation"]:
            for p in sorted(Path("leaf", tag).glob("[012].csv")):
                data = read(p)
                for src in ["ricebd", "paddydoctor", "bokchoy", "cabbage"]:
                    subset = [r for r in data if r["source"] == src]
                    if not subset:
                        continue
                    for key in [
                        "all",
                        "under5",
                        "5plus",
                        "cut",
                        "uncut",
                        "empty_prediction",
                    ]:

                        def match(r, key=key, src=src):
                            mask = int(r["tp"]) + int(r["fn"])
                            if key == "all":
                                return True
                            if key == "empty_prediction":
                                return int(r["tp"]) + int(r["fp"]) == 0
                            if key in ["under5", "5plus"]:
                                return (mask < 0.05 * 256**2) == (key == "under5")
                            return src in ("ricebd", "paddydoctor") and (
                                rows[r["photo_id"]]["edge_cut"] == "yes"
                            ) == (key == "cut")

                        part = [r for r in subset if match(r)]
                        if not part:
                            continue
                        counts = [
                            sum(int(r[k]) for r in part) for k in ["tp", "fp", "fn"]
                        ]
                        out.writerow(
                            [
                                tag,
                                p.stem,
                                src,
                                key,
                                len(part),
                                *counts,
                                round(counts[0] / sum(counts), 5),
                            ]
                        )


if __name__ == "__main__":
    audit()
    diagnose()
