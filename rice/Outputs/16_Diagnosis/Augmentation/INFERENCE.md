# Frozen multi-view inference

The screen used the same 894 Rifat photos and the mask comparison used the same 48 source images. No weights or release decisions changed. The 48 annotated targets served only for evaluation. A separate exploratory verifier uses current screening labels in grouped folds, documented [here](../WithinSampleCV/README.md).

## Orientation

[views.py](views.py) verified cached A probabilities and input identity, then evaluated a horizontal reflection and a 90° counterclockwise turn of the original 512 input tensor. Each output was inverse-transformed exactly before averaging the three sigmoid maps. Context remained the original 256 network map. The combined diagnostic also kept B and the image seen by postprocessing in the original orientation. The mean and each individual view were scored at .90 with the same postprocessing rules.

Direct original-view reruns on all 48 mask images and 22 screen photos reproduced all thresholded raw arrays exactly. Maximum absolute probability differences from cache were 5.96 × 10⁻⁸ and 1.49 × 10⁻⁸ respectively. Replayed incumbent alerts and areas agreed with archived results across all 894 photos. The orientation job took 16.46 s for mask photos and 324.92 s for screening using six CPU threads, including reuse checks and array writes.

The A filtered probability mean yielded 110 healthy and 452 blast alerts. Seven previous blast alerts disappeared and seven different photos were added. The mean also lost seven native small matches and gained two. The single-view outcomes and identities are in stability.csv (local) and photo_views.csv (local).

## Twofold scale test on the 48 mask photos

[zoom.py](zoom.py) decodes the source image, resizes directly to a 1024 square with bicubic interpolation and runs A over nine 512 squares, spaced 256 pixels apart on each axis. Each overlap uses complementary raised-cosine weights. The two-dimensional window weights sum to one throughout. Average 2 × 2 blocks of stitched sigmoid probabilities to return to 512. Threshold on the standard grid. This test compares raw A and raw tiled A. It provides no healthy or blast screening result.

The 432 tile evaluations took 135.33 s with four CPU threads. Source sizes (local) record how much input interpolation was needed. Most mask photos are too small to provide 1024 original pixels on both axes. The marked regions are distributed unevenly.

| Source axes below 1024 | Photos | Native small raw A → tiled | Native tiny raw A → tiled |
|---|---:|---:|---:|
| None | 3 | 8 → 23 of 84 | 1 → 10 of 61 |
| One | 5 | 5 → 7 of 17 | 0 → 0 of 6 |
| Both | 40 | 7 → 7 of 32 | No tiny targets |

Only PS77, PS78 and RB11 meet 1024 on both axes. All ten new tiny matches come from PS77 (three) and PS78 (seven). The original single tiny match is lost. The larger-object tradeoff is substantial. Across all photos, raw larger-region matches drop from 40 to 17 of 106 and pooled native IoU falls from .3062 to .1244. The three sufficiently large originals contain 61 of 67 tiny targets. The apparent scale benefit is confounded by which photographs and labels contain tiny regions. These results cannot establish a universal input resolution requirement.

Matched reference details (local) · Zoom cohort totals (local) · Raw comparison metrics (local)

## Reproduction

Use the existing project Python environment with RicePilot/Training, its .deps folder and Outputs/06_Code on PYTHONPATH. In a fresh copy with the round-15 caches preserved, run views.py and zoom.py before the independent scoring scripts under Benchmark. Generation refuses to overwrite existing arrays. Source and generated SHA-256 values plus ordered IDs are recorded alongside each file in Maps. Completion is recorded in benchmark_ready.json, screen_ready.json and zoom_ready.json.
