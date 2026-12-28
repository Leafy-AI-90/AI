"""End-to-end smoke checks on training photos only."""
from region_live import HERE, read_image, predict
import csv
import json

out = HERE.parents[1]
rows = []
with (HERE / "photo_scores.csv").open() as f:
    eligible = {r["id"]: r for r in csv.DictReader(f) if r["split"] == "train"}
for file in ["10_Round2/approved.csv", "12_Augmentation/Healthy/train.csv"]:
    with (out / file).open(encoding="utf-8-sig") as f:
        candidates = [r for r in csv.DictReader(f) if r["id"] in eligible]
    # Include the first alerting photo in each training group and any earlier guard failures.
    for row in candidates:
        uid = row["id"]
        im = read_image(out / row["photo"], "native")
        for grid in [128, 512]:
            mask, stats = predict(im, grid)
            assert mask.shape == (grid, grid)
            assert stats["alert"] == (stats["baseline_alert"] and not int(eligible[uid]["reject_final"]))
            rows.append(dict(id=uid, **stats))
            print(rows[-1], flush=True)
        if stats["baseline_alert"]:
            break
    else:
        raise AssertionError(file)
(HERE / "smoke.json").write_text(json.dumps(rows, indent=2))
