"""Keep development metrics private by default. Never compare pilot runs."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path


def report(root):
    for path in sorted(Path(root).glob("*/run.json")):
        m = json.loads(path.read_text())
        if m["config"]["pilot"]:
            continue
        counts = defaultdict(lambda: [0, 0, 0])
        for i, source, g, t, tp, fp, fn in m["validation"]:
            v = counts[source, t]
            for j, a in enumerate([tp, fp, fn]):
                v[j] += a
        for (source, t), (tp, fp, fn) in counts.items():
            yield [
                path.parent.name,
                source,
                t,
                tp / (tp + fp + fn),
                m["parameters"],
                m["median_seconds"],
                m["peak_rss_kib"],
            ]


if __name__ == "__main__":
    w = csv.writer(sys.stdout)
    w.writerow(
        [
            "run",
            "source",
            "threshold",
            "development_micro_iou",
            "parameters",
            "seconds_per_tile",
            "process_peak_kib",
        ]
    )
    w.writerows(report(sys.argv[1]))
