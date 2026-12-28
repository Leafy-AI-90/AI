"""Verify the frozen Leafy review and reproduce its two normalized CSVs.

Run python verify.py to check all files in place, or python verify.py EXPORT.json
to build missing artifacts from this specific snapshot. Never overwrite changes.
Paths in the CSVs are relative to 22_FP_Review. Decisions apply only to regions.
"""
import argparse
import csv
import hashlib
import io
import json
import stat
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent
SRC = OUT.parents[1] / "22_FP_Review"
SNAPSHOT = OUT / "Leafy_FP_c8640083b1.json"
EXPORT_SHA = "8d53a9d26a8a13825a5e6f1bc83edbb1b0bd10e3f94cb97790ea2b973e05f6bd"
MASTER_SHA = "e5c702cb776aace546273529ca23f50934e0465c55b041daf904cd1beade0ad4"
DATASET = "c8640083b13dc0054d68fc0ed7bf7184d7f12895855a54067aa04ee945695110"
STATES = {"approve_fp": "No lesion", "reject_fp": "Possible lesion", "hold": "Unsure"}
CATS = "edge tip streak spot discoloration damage occlusion background unclear".split()


def check(valid, message):
    if not valid:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def as_csv(rows):
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def verify(source):
    raw = source.read_bytes()
    check(sha(raw) == EXPORT_SHA, "Different export bytes")
    doc = json.loads(raw)
    check(doc["schema"] == "leafy-region-review/v1" and doc["training_authorized"] is False,
          "Unexpected schema or authorization field")
    master = (SRC / "master.csv").read_bytes()
    check(sha(master) == MASTER_SHA, "Different source master")
    rows = list(csv.DictReader(io.StringIO(master.decode("utf-8-sig"), newline="")))
    identity = [(r["region_id"], r["image_sha256"], r["mask_sha256"]) for r in rows]
    check(sha(json.dumps(identity).encode()) == DATASET == doc["dataset"], "Dataset mismatch")
    entries = {q["region_id"]: q for q in doc["regions"]}
    check(len(entries) == len(doc["regions"]) == len(rows) == 194 and
          set(entries) == {r["region_id"] for r in rows}, "Missing or duplicate ID")
    groups = defaultdict(list)
    images = {}
    for r in rows:
        rid = r["region_id"]
        q = entries[rid]
        for k in ("image_id", "image_sha256", "mask_sha256", "second_category", "priority"):
            check(q[k] == r[k], rid + " mismatch in " + k)
        check(q["proposed_category"] == r["category"], rid + " proposal")
        check(q["category"] in CATS and q["decision"] in STATES and isinstance(q["notes"], str),
              rid + " invalid or pending review")
        if r["image"] not in images:
            images[r["image"]] = sha((SRC / r["image"]).read_bytes())
        check(images[r["image"]] == q["image_sha256"], rid + " photo changed")
        check(sha((SRC / r["mask"]).read_bytes()) == q["mask_sha256"], rid + " mask changed")
        r.update(proposed_category=r["category"], decision=q["decision"], notes=q["notes"],
                 category_changed=int(q["category"] != r["category"]), category=q["category"])
        groups[r["image_id"]].append(r)
    check(len(groups) == len(set(images.values())) == len(images) == 108, "Photo count")
    photos = []
    combinations = Counter()
    for uid, parts in groups.items():
        counts = Counter(r["decision"] for r in parts)
        mixed = len(counts) > 1
        combinations["+".join(k for k in STATES if counts[k])] += 1
        photos.append(dict(image_id=uid, image=parts[0]["image"], image_sha256=parts[0]["image_sha256"],
                           regions=len(parts), **{k: counts[k] for k in STATES},
                           mixed=int(mixed), verdict="mixed" if mixed else parts[0]["decision"]))
    result = {SNAPSHOT: raw, OUT / "regions.csv": as_csv(rows), OUT / "photos.csv": as_csv(photos)}
    summary = dict(schema=doc["schema"], exported_at=doc["exported_at"], dataset=DATASET,
                   master_sha256=MASTER_SHA, export_training_authorized=doc["training_authorized"],
                   sha256={k.name: sha(v) for k, v in result.items()},
                   paths_relative_to="Outputs/22_FP_Review", region_decision_labels=STATES,
                   scope="Photo verdict summarizes reviewed triggers only. Categories default to the first AI proposal.",
                   regions=len(rows), photos=len(photos), decisions=Counter(r["decision"] for r in rows),
                   photo_combinations=combinations, mixed_photos=sum(r["mixed"] for r in photos),
                   categories=Counter(r["category"] for r in rows),
                   changed_categories=sum(r["category_changed"] for r in rows),
                   notes=sum(bool(r["notes"]) for r in rows))
    result[OUT / "verification.json"] = (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode()
    return result, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, nargs="?")
    args = parser.parse_args()
    artifacts, report = verify(args.export or SNAPSHOT)
    for path, content in artifacts.items():
        if args.export and not path.exists():
            with path.open("xb") as target:
                target.write(content)
            if path == SNAPSHOT:
                path.chmod(stat.S_IREAD)
        check(path.read_bytes() == content, "Artifact differs: " + path.name)
    print(json.dumps(report, indent=2))

