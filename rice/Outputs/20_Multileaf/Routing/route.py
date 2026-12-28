"""Frozen scene router. Pass a full EXIF-corrected PIL RGB image to use()."""
import numpy as np
from PIL import Image


def _sampling_lines():
    # 64 orientations x 71 offsets x 30 samples along each line.
    a = np.arange(0, np.pi, np.pi / 64, dtype=np.float32)[:, None, None]
    off = np.arange(-70, 71, 2)[None, :, None]
    pos = np.arange(-58, 59, 4)[None, None, :]
    u = np.cos(a) * pos - np.sin(a) * off
    v = np.sin(a) * pos + np.cos(a) * off
    return tuple(np.rint(95.5 + t).astype(np.intp) for t in (u, v))


_LINES = _sampling_lines()


def _separated(green, pale):
    # Count scanlines containing two green runs with a pale gap.
    def runs(a):
        return a[:, :-3] & a[:, 1:-2] & a[:, 2:-1] & a[:, 3:]

    leaf = runs(green)
    left = np.logical_or.accumulate(leaf, axis=1)
    right = np.logical_or.accumulate(leaf[:, ::-1], axis=1)[:, ::-1]
    return (runs(pale) & left & right).any(axis=1).mean() > 0.18


def _parallel(lines):
    # Require five alternating light/dark boundaries persisting along
    # at least 21 of 30 samples at a common orientation.
    delta = lines[:, 3:] - lines[:, :-3]
    rising = (delta > 20).sum(axis=2) >= 21
    falling = (delta < -20).sum(axis=2) >= 21
    for row in rising.astype(np.int8) - falling:
        hits = row[row != 0]
        if np.count_nonzero(hits[1:] != hits[:-1]) >= 4:
            return True
    return False


def _tiles(a):
    return a.reshape(12, 16, 12, 16).transpose(0, 2, 1, 3).reshape(12, 12, 256)


def use(im):
    """Return a Python bool. True selects the multileaf verifier."""
    rgb = np.asarray(im.resize((192, 192), Image.Resampling.BILINEAR), np.float32)
    r, g, b = rgb.transpose(2, 0, 1)
    green = (g >= r * 0.88) & (g - b > 23) & (g > 32)
    low = np.minimum.reduce((r, g, b))
    pale = (g - b < 16) & (low > 143) & (np.maximum.reduce((r, g, b)) - low < 42)
    if pale.mean() > 0.45:
        return bool(_separated(green, pale) or _separated(green.T, pale.T))
    if green.mean() <= 0.55:
        return False

    # Distributed, directional edges in foliage. The structure tensor
    # distinguishes elongated structures from random high-frequency detail.
    y = 0.30 * r + 0.55 * g + 0.15 * b
    gx = np.roll(y, -1, 1) - np.roll(y, 1, 1)
    gy = np.roll(y, -1, 0) - np.roll(y, 1, 0)
    gx[:, [0, -1]] = 0
    gy[[0, -1]] = 0
    xx, xy, yy = (_tiles(t).mean(2) for t in (gx * gx, gx * gy, gy * gy))
    strength = np.sqrt(xx + yy)
    coherence = np.hypot(xx - yy, 2 * xy) / (xx + yy + 0.01)
    contrast = _tiles(y).std(2)
    blades = ((coherence > 0.55) & (strength > 13) & (contrast > 13)
              & (_tiles(green).mean(2) > 0.35))
    if blades.mean() <= 0.27:
        return False

    lines = y[_LINES]
    if _parallel(lines):
        return True

    # Dense stands also need texture across the frame and no strong
    # indication of a single distinct or smooth blade in the foreground.
    center = np.s_[4:8, 4:8]
    if np.percentile(strength, 25) <= 19 or np.percentile(contrast[center], 25) <= 12:
        return False
    chroma = _tiles((g - r) / (g + 20)).mean(2)
    if chroma[center].std() >= 0.10:
        return False
    variation = lines[:, 15:-15].std(2)
    strips = np.lib.stride_tricks.sliding_window_view(np.minimum(variation, 40), 6, axis=1)
    smoothest = strips.mean(2).min()
    return bool(smoothest > max(11, np.median(variation) / 3))

