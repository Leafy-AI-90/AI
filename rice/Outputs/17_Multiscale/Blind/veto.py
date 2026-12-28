"""Supplement to an existing joint alert. True clears both output grids.

Inputs are EXIF-oriented RGB and aligned sigmoid probabilities. No model,
roster, metadata, image size, or image regions outside A support are features.
"""
import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter


def reason(im, a, c):
    # Limit intervention to a small total area of high-confidence evidence.
    # Consider all peaks, including ones the earlier filter may have removed.
    core = a >= .90
    if not 0 < core.sum() <= 1024:
        return ""
    if not (np.isfinite(a).all() and np.isfinite(c).all()):
        return ""
    support = a >= .50
    sy, sx = np.nonzero(support)
    cy, cx = np.nonzero(core)
    aligned = c[sy // 2, sx // 2]
    agreement = c[cy // 2, cx // 2]
    rgb = np.asarray(im.resize((512, 512), Image.Resampling.BICUBIC), dtype=np.float32)
    # 3x3 averaging makes a small coherent warm patch sufficient to protect
    # an alert without treating a single color-noise pixel as a patch.
    warmth = uniform_filter(rgb[..., 0] - rgb[..., 1], 3)
    median = np.median(warmth[core])
    peak = warmth[support].max()

    # A dispersed or weak response in C must be weak even at its best
    # aligned point. Protect a predominantly warm core or a vivid warm patch.
    if aligned.max() < .50 and agreement.mean() < .20 and median <= 0 and peak < 32:
        return "unsupported"
    # Even if C agrees, the entire broad proposal must lack a warm patch
    # and nearly all the high-confidence core must be green-dominant.
    if peak < 4 and median < -4 and np.percentile(warmth[core], 95) <= 0:
        return "green"
    return ""


def veto(im, a, c, b, base128):
    """Call only on joint-positive photos. B and joint geometry are unused."""
    return bool(reason(im, a, c))
