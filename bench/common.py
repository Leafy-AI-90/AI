"""Fixed development partition shared by both experiments."""

import csv
import random


def rows(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def partition():
    rice = rows("data/rice_round2_split.csv")
    leaf = rows("leaf/base/split.csv")
    parents = {}

    def root(i):
        parents.setdefault(i, i)
        if parents[i] != i:
            parents[i] = root(parents[i])
        return parents[i]

    for block, key in [(rice, "photo"), (leaf, "photo_id")]:
        for r in block:
            parents[root(r[key])] = root(r["group"])
    for r in rows("leaf/pairs.csv"):
        parents[root(r["photo_id_a"])] = root(r["photo_id_b"])
    # Original lesion holdout, external references and quarantine never enter either task.
    locked = {
        root(r["photo"])
        for r in rice
        if r["split"] != "train" or r["excluded"] == "True"
    }
    allowed = {r["photo"] for r in rice if r["source"] in ("paddydoctor", "ricebd")}
    allowed.update(r["photo_id"] for r in leaf if r["source"] == "bokchoy")
    val = {root(r["photo_id"]) for r in leaf if r["split"] != "train"}
    reserved = {root(r["photo_id"]) for r in leaf}
    for src in ("ricebd", "paddydoctor"):
        pool = sorted(
            {root(r["photo"]) for r in rice if r["source"] == src} - reserved - locked
        )
        random.Random(42).shuffle(pool)
        val.update(pool[: round(len(pool) * 0.2)])
    return {
        i: (
            "locked" if root(i) in locked else "val" if root(i) in val else "train",
            root(i),
        )
        for i in sorted(allowed)
    }
