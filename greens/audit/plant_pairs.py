"""Secondary screen for photographs sharing a translated or rotated plant.

Use only annotated foreground, even on frames where the blue conveyor dominates.
A candidate is evidence for visual review. Never infer unique plant IDs from it.
"""

from collections import defaultdict

import cv2 as cv
import numpy as np

WIDTH = 812
HEIGHT = 620
COLUMNS = (
    "left",
    "right",
    "left_split",
    "right_split",
    "cross_split",
    "matches",
    "inliers",
    "span_px",
    "scale",
    "rotation",
    "flag",
)


def init():
    cv.setNumThreads(1)
    cv.setRNGSeed(20261228)
    cv.ocl.setUseOpenCL(False)


def features(rgb, mask):
    gray = cv.resize(
        np.asarray(rgb.convert("L")), (WIDTH, HEIGHT), interpolation=cv.INTER_AREA
    )
    m = cv.resize(np.asarray(mask), (WIDTH, HEIGHT), interpolation=cv.INTER_NEAREST)
    m = cv.erode(m, np.ones((11, 11), np.uint8)) * 255
    detector = cv.SIFT_create(contrastThreshold=0.018)
    keys, d = detector.detectAndCompute(gray, m)
    if not keys:
        return np.empty((0, 2), np.float32), np.empty((0, 128), np.float32)
    keep = sorted(range(len(keys)), key=lambda k: -keys[k].response)[:128]
    pts = np.array([keys[k].pt for k in keep], dtype=np.float32)
    d = d[keep]
    return pts, np.sqrt(d / np.maximum(d.sum(axis=1, keepdims=True), 1.0))


def screen(images, data, points=None):
    """Search all frames for distinctive correspondences then fit pairwise similarities."""
    init()
    all_d = np.vstack([d for _, d in data])
    all_pts = np.vstack([p for p, _ in data])
    owners = np.repeat(np.arange(len(data)), [len(d) for _, d in data])
    flann = cv.flann_Index(all_d, {"algorithm": 1, "trees": 4})
    hits, dist = flann.knnSearch(all_d, 6, params={"checks": 64})
    votes = defaultdict(set)
    for k, (indices, d) in enumerate(zip(hits, dist)):
        left = int(owners[k])
        other = np.flatnonzero(owners[indices] != left)
        if len(other) < 2 or d[other[0]] >= 0.78**2 * d[other[1]]:
            continue
        match = indices[other[0]]
        right = int(owners[match])
        a, b = sorted((left, right))
        pair = (k, match) if left == a else (match, k)
        votes[a, b].add(pair)
    result = []
    for (a, b), pairs in sorted(votes.items()):
        if len(pairs) < 3:
            continue
        src, dst, seen_src, seen_dst = [], [], set(), set()
        for i, j in sorted(pairs):
            x = tuple(all_pts[i].round())
            y = tuple(all_pts[j].round())
            if x in seen_src or y in seen_dst:
                continue
            src.append(all_pts[i])
            dst.append(all_pts[j])
            seen_src.add(x)
            seen_dst.add(y)
        if len(src) < 3:
            continue
        A, mask = cv.estimateAffinePartial2D(
            np.array(src),
            np.array(dst),
            method=cv.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=1000,
        )
        if A is None or mask is None:
            continue
        good_pts = np.array(src)[mask.ravel().astype(bool)]
        n = len(good_pts)
        span = np.linalg.norm(np.ptp(good_pts, axis=0))
        scale = np.hypot(A[1, 0], A[0, 0])
        rotation = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
        l, r = images[a], images[b]
        result.append(
            {
                "left": l["photo_id"],
                "right": r["photo_id"],
                "left_split": l["split"],
                "right_split": r["split"],
                "cross_split": int(l["split"] != r["split"]),
                "matches": len(src),
                "inliers": n,
                "span_px": round(float(span), 2),
                "scale": round(float(scale), 4),
                "rotation": round(float(rotation), 2),
                "flag": int(n >= 5 and span >= 30 and 0.8 <= scale <= 1.25),
            }
        )
        if points is not None and result[-1]["flag"]:
            for x, y, good in zip(src, dst, mask.ravel()):
                if good:
                    points.append(
                        {
                            "left": l["photo_id"],
                            "right": r["photo_id"],
                            "x1": float(x[0]),
                            "y1": float(x[1]),
                            "x2": float(y[0]),
                            "y2": float(y[1]),
                        }
                    )
    result.sort(
        key=lambda x: (-x["flag"], -x["inliers"], -x["span_px"], x["left"], x["right"])
    )
    return result
