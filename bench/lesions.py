"""Build native development frames with explicit supervised pixel masks."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from common import partition, rows
from PIL import Image, ImageDraw


def prepare(photos, labels, dest):
    s = partition()
    audit = rows(labels / "backlog_triage.csv")
    u = rows(labels / "uncertain.csv")
    assert len(u) == 1164 and len(audit) == 1064
    decisions = {int(r["uncertain_csv_line"]): r for r in audit}
    assert len(decisions) == len(audit)
    assert Counter(r["bin"] for r in audit) == {
        "OUTLINE": 44,
        "EXCLUDE": 900,
        "ESCALATE": 120,
    }
    ignore = defaultdict(list)
    polys = defaultdict(list)
    counts = Counter()
    added = set()
    original = rows(labels / "outlines.csv")
    assert len(original) == 2396
    for r in original:
        i = r["photo_id"]
        polys[i].append(r)
        if "source=backlog_triage" in r["note"]:
            added.add((i, r["spot_number"]))
            counts["added_" + s[i][0]] += 1
    assert added == {
        (r["photo_id"], r["spot_number"]) for r in audit if r["bin"] == "OUTLINE"
    }
    for n, r in enumerate(u, 2):
        d = decisions.get(n)
        if d:
            assert all(r[k] == d[k] for k in r)
            if d["bin"] == "OUTLINE":
                continue
            if (
                d["bin"] == "EXCLUDE"
                and not d["photo_level_positive"]
                and d["reason"]
                not in {
                    "below_escalation_cap",
                    "fleck or narrow mark below minimum span",
                    "image boundary cuts off mark below minimum span",
                    "image distortion at mark",
                }
            ):
                continue
        counts["ignored_marks"] += 1
        ignore[r["photo_id"]].append((int(r["approx_x"]), int(r["approx_y"])))
    dest.mkdir(exist_ok=False, parents=True)
    manifest = []
    seen = {}
    for i, ann in sorted(polys.items()):
        role, g = s[i]
        if role == "locked":
            continue
        rotations = {int(r["rotation_applied"]) for r in ann}
        assert len(rotations) == 1
        with Image.open(photos / (i + ".jpg")) as image:
            im = image.convert("RGB").rotate(-rotations.pop(), expand=True)
        assert im.size == (int(ann[0]["width_px"]), int(ann[0]["height_px"]))
        digest = hashlib.sha256(im.tobytes()).hexdigest()
        assert seen.setdefault(digest, role) == role
        # 0 background, 1 positive, 255 unknown. Positives take precedence.
        mask = Image.new("L", im.size)
        draw = ImageDraw.Draw(mask)
        for x, y in ignore[i]:
            draw.rectangle((x - 128, y - 128, x + 128, y + 128), 255)
        active = []
        for r in ann:
            v = np.array(json.loads(r["polygon"])).reshape(-1, 2)
            if np.ptp(v, axis=0).max() < (21 if i.startswith("PDD") else 15):
                draw.polygon(v.round().astype(int).flatten().tolist(), 255)
            else:
                active.append(v)
        if not active:
            continue
        for v in active:
            draw.polygon(v.round().astype(int).flatten().tolist(), 1)
        rgb = np.asarray(im)
        m = np.asarray(mask)
        np.save(dest / (i + ".npy"), np.dstack([rgb, m]))
        counts[role] += 1
        manifest.append(
            {
                "id": i,
                "split": role,
                "group": g,
                "source": ann[0]["source_dataset"],
                "centres": [v.mean(0).tolist() for v in active],
            }
        )
    assert not {r["group"] for r in manifest if r["split"] == "train"} & {
        r["group"] for r in manifest if r["split"] == "val"
    }
    (dest / "frames.json").write_text(json.dumps(manifest))
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("photos", "labels", "dest"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    prepare(a.photos, a.labels, a.dest)
