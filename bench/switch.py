"""Qualitative training pool challenge: does moving a prompt change blade?"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
from common import partition, rows
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt


def check(folder, photos):
    groups = defaultdict(list)
    s = partition()
    for r in rows("bench/paired_blades.csv"):
        i = r["photo_id"]
        assert s[i][0] == "train"
        groups[i].append(r)
    n = 256
    out = Image.new("RGB", (3 * n, len(groups) * n))
    config = json.loads((folder / "validation.json").read_text())["config"]
    assert config["crop"] == "rice" and config["size"] == n
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(folder / "model.onnx"), options)
    for j, (i, rr) in enumerate(groups.items()):
        assert len(rr) == 2
        image = Image.open(photos / (i + ".jpg")).convert("RGB")
        assert image.size == (1024, 1024)
        im = image.resize((n, n))
        out.paste(im, (0, j * n))
        masks = []
        for k, r in enumerate(rr):
            m = Image.new("L", image.size)
            ImageDraw.Draw(m).polygon(json.loads(r["polygon"]), 1)
            masks.append(np.asarray(m))
            dist = distance_transform_edt(np.pad(np.asarray(m.resize((n, n), 0)), 1))[
                1:-1, 1:-1
            ]
            y, x = np.unravel_index(dist.argmax(), dist.shape)
            rgb = np.asarray(im, dtype="f").transpose(2, 0, 1)[None] / 255
            prob = sess.run(
                None,
                {"rgb": rgb, "click": np.array([[(x + 0.5) / n, (y + 0.5) / n]], "f")},
            )[0][0, 0]
            v = Image.composite(
                Image.new("RGB", im.size, "cyan"),
                im,
                Image.fromarray(((prob >= 0.5) * 110).astype("uint8")),
            )
            d = ImageDraw.Draw(v)
            pts = np.array(json.loads(r["polygon"])).reshape(-1, 2) / 1023 * (n - 1)
            d.line([tuple(p) for p in pts] + [tuple(pts[0])], fill="magenta", width=1)
            d.ellipse([x - 3, y - 3, x + 3, y + 3], fill="red")
            out.paste(v, ((k + 1) * n, j * n))
        assert not (masks[0] & masks[1]).any(), i
    out.save(folder / "switch.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--photos", type=Path, default=Path("photos"))
    a = p.parse_args()
    check(a.folder, a.photos)
