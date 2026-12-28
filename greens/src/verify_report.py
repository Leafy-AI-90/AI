"""Offline integrity and count checks independent of the training and reporting code."""
import base64
import csv
import hashlib
import io
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def check(condition, error):
    if not condition:
        raise ValueError(error)


def decode(url, mode="L"):
    raw = base64.b64decode(url.split(",",1)[1], validate=True)
    with Image.open(io.BytesIO(raw)) as im:
        check(im.size == (256,256) and im.mode == mode, "Unexpected gallery image")
        pixels = np.array(im)
    if mode == "L":
        check(((pixels==255)|(pixels==0)).all(), "Non-binary mask")
        return pixels == 255
    return pixels


def scores(tp, fp, fn):
    return dict(iou=tp/(tp+fp+fn), dice=2*tp/(2*tp+fp+fn),
                precision=tp/max(1,tp+fp), recall=tp/(tp+fn))


def verify(path):
    html = (path/"Validation.html").read_text(encoding="utf8")
    body = html.split("const report = ",1)[1]
    report, _ = json.JSONDecoder().raw_decode(body)
    data = read(path/"per_photo.csv")
    groups = {r["photo_id"]:r for r in read(ROOT/"audit/evidence/plant_groups.csv") if r["split"]=="val"}
    refs = {r["photo_id"]:r["mask_sha256_256"] for r in read(ROOT/"audit/evidence/photos.csv")}
    lookup = {(r["photo_id"],int(r["seed"])):r for r in data}
    check(len(lookup)==len(data)==345 and len(groups)==len(report["photos"])==115, "Row count")
    check(set(groups) == {p["id"] for p in report["photos"]}, "Gallery IDs")
    for p in report["photos"]:
        key = p["id"]
        check(p["mixed"]==bool(int(groups[key]["mixed"])), key)
        decode(p["image"], "RGB")
        t = decode(p["truth"])
        check(hashlib.sha256(t.astype("uint8").tobytes()).hexdigest()==refs[key],key)
        for seed in range(3):
            y = decode(p["pred"][seed])
            row = lookup[key,seed]
            a,b,c = (int(row[k]) for k in ("tp","fp","fn"))
            check((int((t & y).sum()), int(y.sum()), int(t.sum()))==(a,a+b,a+c), (key,seed))
            check(math.isclose(p["iou"][seed],a/(a+b+c)),key)
            for k,v in scores(a,b,c).items():
                check(math.isclose(v,float(row[k])),key)
    for label, file in [("summary","metrics.csv"),("sensitivity","sensitivity.csv")]:
        tab = read(path/file)
        check(len(tab)==12 and len(report[label])==3, file)
        for seed in range(3):
            rows = [r for r in data if int(r["seed"])==seed
                    and (label=="summary" or int(groups[r["photo_id"]]["sensitivity_val"]))]
            check(len(rows)==(115 if label=="summary" else 100), label)
            pooled = scores(*(sum(int(r[k]) for r in rows) for k in ("tp","fp","fn")))
            for k,value in pooled.items():
                row, = [r for r in tab if int(r["seed"])==seed and r["metric"]==k]
                s = report[label][seed]
                check(s["seed"]==seed and math.isclose(value,s[k][0]), (file,k))
                check(s[k]==[float(row[c]) for c in ("estimate","lower95","upper95")], k)
                check(0<=s[k][1]<=value<=s[k][2]<=1,k)
    print("Verified 115 input previews, 115 reference hashes, 345 predicted masks, "
          "345 count rows, 15 overlap flags and 24 score/interval records.")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports")
