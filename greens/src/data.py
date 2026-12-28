"""Read the original version 1 archive in memory and rasterize only published polygons."""
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
ZIP = ROOT / "data/raw/Bok_Choy_Dataset.zip"
WEIGHTS = ROOT / "weights/mobilenet_v3_large-5c1a4163.pth"
DIGEST = "0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160"


def prepare():
    if hashlib.sha256(ZIP.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected release")
    images, masks, records = [], [], []
    with zipfile.ZipFile(ZIP) as z:
        def read(path):
            return z.read("Bok_Choy_Dataset/" + path)

        for part, count, polys in [("train", 460, 725), ("val", 115, 184)]:
            rows = json.loads(read(part + ".json"))["samples"]
            total = 0
            for row in rows:
                label = json.loads(read(row["label"]))
                with Image.open(io.BytesIO(read(row["image"]))) as image:
                    if image.size != (label["imageWidth"], label["imageHeight"]):
                        raise ValueError(row)
                    images.append(np.asarray(image.convert("RGB").resize((256, 256))))
                    raster = Image.new("L", image.size)
                draw = ImageDraw.Draw(raster)
                polygons = [a for a in label["shapes"] if a["shape_type"] == "polygon"]
                for a in polygons:
                    draw.polygon([v for xy in a["points"] for v in xy], fill=1)
                mask = np.asarray(raster.resize((256, 256), Image.Resampling.NEAREST))
                if not mask.any():
                    raise ValueError(row)
                masks.append(mask)
                total += len(polygons)
                records.append((row["id"], part, len(polygons), int(mask.sum()),
                                hashlib.sha256(mask.tobytes()).hexdigest()))
            if len(rows) != count or total != polys:
                raise ValueError("Unexpected split totals")
    if len(set(r[0] for r in records)) != len(records):
        raise ValueError("Duplicate photo ID")
    return records, torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2), torch.from_numpy(np.stack(masks))[:, None]
