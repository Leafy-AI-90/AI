"""Micro scores with source stratified group bootstrap and paired ablation."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def score(c):
    tp, fp, fn = c.T
    return np.column_stack(
        [
            tp / (tp + fp + fn),
            2 * tp / (2 * tp + fp + fn),
            tp / (tp + fp),
            tp / (tp + fn),
        ]
    )


def sample(data, sources):
    estimates = []
    draws = []
    rng = np.random.default_rng(42)
    for name in sources:
        groups = defaultdict(lambda: np.zeros(3))
        for r in data:
            if r["source"] == name:
                groups[r["group"]] += np.array([int(r[k]) for k in ("tp", "fp", "fn")])
        a = np.stack([groups[g] for g in sorted(groups)])
        estimates.append(a.sum(0))
        draws.append(a[rng.integers(len(a), size=(10000, len(a)))].sum(1))
    return score(np.stack([sum(estimates), *sum(draws)]))


def report():
    results = {}
    with open("leaf/results.csv", "w") as f:
        w = csv.writer(f)
        w.writerow(["run", "source", "seed", "metric", "value", "lower95", "upper95"])
        for tag in ["base", "ablation", "change"]:
            for seed in range(3):
                path = Path("leaf") / tag / f"{seed}.csv"
                if tag != "change":
                    if not path.exists():
                        continue
                    with path.open() as stream:
                        data = list(csv.DictReader(stream))
                for name in ["rice", "ricebd", "paddydoctor", "bokchoy", "cabbage"]:
                    if name == "cabbage" and tag != "ablation":
                        continue
                    if tag == "change":
                        if ("ablation", seed, name) not in results or (
                            "base",
                            seed,
                            name,
                        ) not in results:
                            continue
                        v = (
                            results["ablation", seed, name]
                            - results["base", seed, name]
                        )
                    else:
                        v = sample(
                            data,
                            ["ricebd", "paddydoctor"] if name == "rice" else [name],
                        )
                    results[tag, seed, name] = v
                    for k, metric in enumerate(["IoU", "Dice", "precision", "recall"]):
                        w.writerow(
                            [
                                tag,
                                name,
                                seed,
                                metric,
                                *np.round(
                                    [v[0, k], *np.quantile(v[1:, k], [0.025, 0.975])], 6
                                ),
                            ]
                        )
        for tag, seed, name in list(results):
            if seed or (tag, 2, name) not in results:
                continue
            x = np.stack([results[tag, s, name][0] for s in range(3)])
            for k, metric in enumerate(["IoU", "Dice", "precision", "recall"]):
                for kind, func in [("min", min), ("max", max)]:
                    w.writerow(
                        [tag, name, kind, metric, round(func(x[:, k]), 6), "", ""]
                    )


if __name__ == "__main__":
    report()
