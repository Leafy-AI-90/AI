"""Reproduce on the fit and development roster only. Uses the project Python
environment and path setup for Fusion; see veto_manifest.json for relative paths.
The perturbations are an input stress check, not new independent examples or
fresh model inference. No parameters are estimated using development labels.
"""
import csv
import hashlib
import json
from pathlib import Path
from collections import Counter

import numpy as np
from PIL import Image, ImageFilter
# The earlier policy imports an unrelated module also called veto.
import sys
import importlib.util
HERE = Path(__file__).resolve().parent
sys.path[:] = [p for p in sys.path if Path(p).resolve() != HERE]
from fusion import screen_flags
from tiles import candidate
spec = importlib.util.spec_from_file_location("local_pigment", HERE / "veto.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
reason = module.reason

ROOT = HERE.parent
ROSTER = ROOT / "Training/logs/roster.csv"
CONTEXT = ROOT / "Fusion/context.npz"
SEED = 230719
REPEATS = 8


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def perturb(im, a, c, rng):
    # D4 maps move with RGB. Independently test mild channel and exposure
    # changes, blur and one C-pixel registration error using edge padding.
    turns = int(rng.integers(4))
    step = int(rng.choice([-1, 1]))
    gain = rng.uniform(.88, 1.12) * rng.uniform(.955, 1.045, 3).astype(np.float32)
    rgb = np.asarray(im.resize((512, 512)), dtype=np.float32)
    rgb = np.clip(rgb * gain, 0, 255).astype(np.uint8)
    aug = Image.fromarray(np.rot90(rgb, turns)[:, ::step])
    aug = aug.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, .9))))
    dy, dx = rng.integers(0, 3, size=2)
    shifted = np.pad(c, 1, mode="edge")[dy:dy+256, dx:dx+256]
    return aug, np.rot90(a, turns)[:, ::step], np.rot90(shifted, turns)[:, ::step]


def check():
    with ROSTER.open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert Counter(r["role"] for r in rows) == {"fit": 439, "dev": 68}
    with np.load(CONTEXT, allow_pickle=False) as data:
        keys = data["ids"].astype(str)
        assert len(set(keys)) == len(keys) and set(keys) <= {r["id"] for r in rows}
        ctx = dict(zip(keys, data["c"], strict=True))

    hashes = hashlib.sha256()
    counts = {}
    rng = np.random.default_rng(SEED)
    for role in ("fit", "dev"):
        counts[role] = {}
        for r in rows:
            if r["role"] != role:
                continue
            tally = counts[role].setdefault(r["kind"], Counter())
            tally["n"] += 1
            path = ROOT / "Training/cache" / ("%03d.npz" % int(r["index"]))
            hashes.update(bytes.fromhex(digest(path)))
            with np.load(path, allow_pickle=False) as sample:
                a = sample["teacher"].astype(np.float32)
                raw = candidate.alert(candidate.policy.project(a, 128) >= .90)
                assert bool(raw) == (r["id"] in ctx), "Context and raw eligibility differ"
                if not raw:
                    continue
                im = Image.fromarray(sample["rgb"]).convert("RGB")
            tally["raw"] += 1
            c = ctx[r["id"]].astype(np.float32)
            joint = screen_flags(im, a, c)["joint"]
            why = reason(im, a, c)
            tally["raw_veto"] += int(bool(why))
            if not joint:
                continue
            tally["joint"] += 1
            tally["removed"] += int(bool(why))
            if why:
                tally[why] += 1
            hits = 0
            if (a >= .9).sum() <= 1024:
                for _ in range(REPEATS):
                    hits += int(bool(reason(*perturb(im, a, c, rng))))
                tally["augmented_small_alerts"] += REPEATS
                tally["augmented_removed"] += hits
                tally["originals_ever_removed_in_stress"] += int(hits > 0)
        print(role, counts[role], flush=True)

    paths = [HERE/"veto.py", HERE/"check_veto.py", ROSTER, CONTEXT, ROOT/"Fusion/fusion.py"]
    manifest = {
        "runtime": "veto.py only, called after joint eligibility",
        "sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in paths},
        "cache_sha256_of_binary_digests_fit_then_dev_in_roster_order": hashes.hexdigest(),
        "pythonpath_from_project": ["RicePilot/Training", "RicePilot/Training/.deps",
                                    "Outputs/06_Code", "Outputs/09_Reviewed/Code",
                                    "Outputs/17_Multiscale/Fusion"],
        "method": "Hand-set thresholds after fit-only inspection of small alerts. No dev tuning.",
        "scope": "Cached RGB and teacher A, Fusion context C. Cached RGB may be resized from native. Joint via screen_flags.",
        "stress": "Eight D4/color/blur/registration variants per eligible small alert with cached responses, no fresh inference.",
        "seed": SEED,
        "counts": counts,
    }
    print(json.dumps(manifest, indent=2))
    return manifest


if __name__ == "__main__":
    check()
