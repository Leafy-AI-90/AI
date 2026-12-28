"""Compute validation differences with paired group resampling per source."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def counts(folder, threshold):
    run = json.loads((folder if folder.is_file() else folder / "run.json").read_text())
    if run["config"]["pilot"]:
        raise ValueError("Pilot runs are excluded")
    results = {}
    for i, s, g, t, tp, fp, fn in run["validation"]:
        if t == threshold:
            key = (s, g, i)
            assert key not in results
            results[key] = np.array([tp, tp + fp + fn], dtype=np.float64)
    assert results and len(results) == run["validation_frames"]
    return results


def compare(a, b, draws=10000):
    if set(a) != set(b):
        raise ValueError("Different validation frames or groups")
    if len({i for s, g, i in a}) != len(a):
        raise ValueError("Repeated photograph")
    rng = np.random.default_rng(42)
    for source in sorted({s for s, g, i in a}):
        grouped = defaultdict(lambda: np.zeros((2, 2)))
        for key in sorted(a):
            s, g, _i = key
            if s == source:
                grouped[g] += np.stack((a[key], b[key]))
        x = np.stack(list(grouped.values()))

        def diff(z):
            ratios = z[..., 0] / z[..., 1]
            return ratios[..., 1] - ratios[..., 0]

        result = diff(x.sum(0))
        if len(x) < 2:
            yield source, len(x), float(result), None
            continue
        estimates = []
        for j in range(0, draws, 128):
            ix = rng.integers(len(x), size=(min(128, draws - j), len(x)))
            estimates.extend(diff(x[ix].sum(axis=1)))
        yield (
            source,
            len(x),
            float(result),
            np.quantile(estimates, [0.025, 0.975]).tolist(),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("baseline", type=Path)
    p.add_argument("candidate", type=Path)
    p.add_argument("--threshold", type=float, default=0.85)
    args = p.parse_args()
    for values in compare(
        counts(args.baseline, args.threshold), counts(args.candidate, args.threshold)
    ):
        print(json.dumps(values))
