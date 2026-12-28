"""Region-level evidence for an all-proposals veto on the A_filtered prediction."""
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
from scipy.ndimage import binary_dilation, label
from scipy.special import expit

NEIGH = np.ones((3, 3), bool)
LEVELS = (32, 64, 160, 256)


def pooled(level, pixels):
    y, x = pixels
    step = 128 // level.shape[1]
    # Area weighting by pixel count avoids upsampling the feature maps.
    return level[:, y // step, x // step].mean(axis=1, dtype=np.float64)


def proposals(prob128, features):
    active = prob128 >= .90
    ids, n = label(active, NEIGH)
    eligible = np.flatnonzero(np.bincount(ids.ravel(), minlength=n + 1)[1:] >= 8) + 1
    for k in eligible:
        component = ids == k
        ring = (binary_dilation(component, NEIGH, iterations=5)
                & ~binary_dilation(component, NEIGH) & ~active)
        inside = np.nonzero(component)
        outside = np.nonzero(ring) if ring.any() else inside
        vector = []
        for index, channels in enumerate(LEVELS, 1):
            level = features[index]
            side = 128 >> (index - 1)
            assert level.shape == (channels, side, side)
            avg = pooled(level, inside)
            vector.extend((avg, avg - pooled(level, outside)))
        yield int(k), component, np.concatenate(vector)


@lru_cache(maxsize=1)
def params():
    data = json.loads(Path(__file__).with_name("frozen.json").read_text())
    return np.array(data["weights"]), data["bias"], data["cutoff"]


def filter_mask(im, pred128, prob128, features, pred512=None):
    answer = np.array(pred128 if pred512 is None else pred512, dtype=bool, copy=True)
    ids, count = label(pred128, NEIGH)
    if np.bincount(ids.ravel(), minlength=count + 1)[1:].max(initial=0) < 8:
        return answer
    weights, bias, cutoff = params()
    scores = [expit(x @ weights + bias) for _, _, x in proposals(prob128, features)]
    if scores and max(scores) < cutoff:
        answer.fill(False)
    return answer
