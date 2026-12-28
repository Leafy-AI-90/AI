"""Turn the checked CSV tables into a portable Markdown scorecard."""
import csv
import statistics
from pathlib import Path
import sys

M = ["iou","dice","precision","recall"]
LABELS = ["IoU", "Dice", "Precision", "Recall"]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def pct(x):
    return f"{float(x):.2%}"


def results(path):
    rows = read(path)
    lines = ["| Seed | IoU | Dice | Precision | Recall |", "|---:|---:|---:|---:|---:|"]
    for seed in ["0","1","2"]:
        q = {r["metric"]:r for r in rows if r["seed"] == seed}
        cells = [f"{pct(q[m]['estimate'])} ({pct(q[m]['lower95'])}–{pct(q[m]['upper95'])})" for m in M]
        lines.append("| " + " | ".join([seed, *cells]) + " |")
    columns = [[float(r["estimate"]) for r in rows if r["metric"]==m] for m in M]
    lines += ["| Mean | " + " | ".join(pct(statistics.mean(c)) for c in columns) + " |",
              "| Range | " + " | ".join(f"{pct(min(c))}–{pct(max(c))}" for c in columns) + " |"]
    return lines


def main(folder):
    groups = read(folder / "subgroups.csv")
    lines = [
        "# Shanghai bok choy | Phase 1 scorecard", "",
        "[Open the offline validation viewer](Validation.html) · [Dataset audit](../audit/README.md) · [Reproduction guide](../PROTOCOL.md)",
        "", "## Published split", "",
        "Each entry gives a pooled pixel estimate followed by a 95% bootstrap interval for that seed. "
        "The mean and range describe three runs, with no checkpoint selection. The foreground combines all labelled plants in each photograph.",
        "", *results(folder / "metrics.csv"), "",
        "All 115 original validation photos. Each interval resamples photos 10,000 times. "
        "Possible repeated plants make these intervals conditional on the available photographs.", "",
        "## Check for overlap with training", "",
        *results(folder / "sensitivity.csv"), "",
        "The same predictions were rescored on 100 retained photographs. The check removes 15 validation photos "
        "linked to training photos by the foreground screen. Intervals resample the 97 retained groups 10,000 times. "
        "The screen can miss repeated views or join different plants.", "",
        "## Performance by scene", "",
        "Groups can overlap. The frame-edge flag comes from the reference polygons. Some cropped plants are unlabelled. "
        "A photo with one labelled plant can still show other foliage.", "",
        "| Group | Photos | Seed 0 IoU | Seed 1 IoU | Seed 2 IoU |", "|---|---:|---:|---:|---:|"
    ]
    for group in dict.fromkeys(r["group"] for r in groups):
        g = [r for r in groups if r["group"]==group]
        lines.append(f"| {group.capitalize()} | {g[0]['n']} | " + " | ".join(pct(r["iou"]) for r in g) + " |")
    lines += ["", "## Lowest mean overlap", "",
              "Sorted by mean per-photo IoU across all three seeds. The viewer supports searching by photo ID.", "",
              "| Photo | Labelled plants | Seed 0 | Seed 1 | Seed 2 | Possible training overlap |",
              "|---|---:|---:|---:|---:|---|"]
    photos = {}
    for row in read(folder / "per_photo.csv"):
        photos.setdefault(row["photo_id"], []).append(row)
    for key, g in sorted(photos.items(),key=lambda pair: sum(float(r["iou"]) for r in pair[1]))[:10]:
        flags = "Yes" if g[0]["sensitivity_val"]=="0" else "No"
        lines.append(f"| {key} | {g[0]['plants']} | " + " | ".join(pct(r["iou"]) for r in g) + f" | {flags} |")
    lines += ["", "## Interpretation", "",
              "The masks measure agreement with supplied whole-plant annotations at 256 × 256. "
              "This experiment cannot evaluate selection of an individual choy sum leaf, user taps, physical area, nutrient levels or generalisation to camera phones.",
              "", "[Primary estimates](metrics.csv) · [Sensitivity estimates](sensitivity.csv) · [Per-photo counts](per_photo.csv) · [Subgroups](subgroups.csv) · [Replay record](verification.json)", ""]
    import os
    prefix = Path(os.path.relpath(Path(__file__).resolve().parents[1],folder)).as_posix()
    markdown = "\n".join(lines).replace("](../", "]("+prefix+"/")
    (folder / "RESULTS.md").write_text(markdown,encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/"reports")
