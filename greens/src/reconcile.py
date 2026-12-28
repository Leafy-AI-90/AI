"""Optional, online, read-only check against the earlier project's conversion."""
import csv
import hashlib
import io
import json
import urllib.request
import zipfile

from acquire import ZIP, ZSHA, verify

COMMIT = "8a71edcd01d297b8a9d281530b4e6214233e82ad"
BASE = f"https://raw.githubusercontent.com/Leafy-AI-90/AI/{COMMIT}/leaf/"


def rows(name):
    with urllib.request.urlopen(BASE + name, timeout=60) as stream:
        data = stream.read()
    print(name, hashlib.sha256(data).hexdigest())
    return csv.DictReader(io.StringIO(data.decode("utf-8-sig")))


def reconcile():
    verify(ZIP, ZSHA)
    print("Reference", COMMIT)
    split = [(r["photo_id"], r["split"]) for r in rows("bok_split.csv")]
    original = [(r["photo_id"],int(r["spot_number"]),int(r["width_px"]),int(r["height_px"]),
                 json.loads(r["polygon"])) for r in rows("leaf_outlines_v2.csv")
                if r["source_dataset"] == "bokchoy"]
    fresh, folds = [], []
    with zipfile.ZipFile(ZIP) as data:
        def read(name):
            return json.loads(data.read("Bok_Choy_Dataset/" + name))

        for part in ["train", "val"]:
            for entry in read(part + ".json")["samples"]:
                key = entry["id"]
                folds.append((key,part))
                label = read(entry["label"])
                shapes = [s for s in label["shapes"] if s["shape_type"] == "polygon"]
                for i,s in enumerate(shapes,1):
                    fresh.append((key,i,label["imageWidth"],label["imageHeight"],
                                  [v for pair in s["points"] for v in pair]))
    if folds != split or original != fresh or len(fresh) != 909:
        raise ValueError("Disagreement with reference conversion")
    print(f"Matched {len(folds)} ordered assignments and {len(fresh)} polygon records "
          f"including {sum(len(row[-1]) for row in fresh)//2} vertices.")


if __name__ == "__main__":
    reconcile()
