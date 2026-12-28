# What the existing photos show about scale and orientation

[Diagnosis](../../README.md) · Interactive targets (local) · [Fixed protocol](protocol.md) · [Map generation and source resolution](../INFERENCE.md) · [Reproduce from saved maps](run.ps1)

## Fixed three-view test

Only A probabilities changed. Horizontal reflection and a 90° counterclockwise rotation were inverted, then averaged with original probabilities using equal weights. Context, B, photo orientation, 0.90 cutoff and prior filters stayed fixed. This tests inference behavior. It does not measure the effect of training-time augmentation.

| Rule | Healthy / 420 | Blast / 474 | Earlier blast lost / gained | Small 128 / 116 | Small 512 / 133 | Tiny 512 / 67 |
|---|---:|---:|---:|---:|---:|---:|
| A_filtered | 115 | 452 | 0 / 0 | 27 | 23 | 2 |
| Reflected | 121 | 453 | 5 / 6 | 23 | 21 | 1 |
| Rotated | 126 | 458 | 6 / 12 | 24 | 22 | 2 |
| Mean then filtered | 110 | 452 | 7 / 7 | 24 | 18 | 0 |
| Combined | 113 | 452 | 0 / 0 | 34 | 26 | 2 |
| Mean then combined | 105 | 450 | 9 / 7 | 30 | 24 | 3 |

Of 133 native small references, 14 match in all three filtered views, 16 in some views and 103 in none. Mean filtering misses seven earlier small matches and gains two. On the 128 grid it loses six and gains three. Mean combined loses five and gains three relative to combined at 512. The change in view matters but cannot explain the many targets missed in every orientation.

Stability (local) · All metrics (local) · Paired regions (local) · Paired decisions (local) · Screen changes (local) · Both grids (local) · [Map generator](../views.py) · [Scoring](score.py)

## Fixed 2× detail test

A separate raw A pass uses a 1024-square input, nine 512 crops at 256-pixel strides, raised-cosine weighted probability blending and 2×2 averaging back to 512. The 128 grid uses the usual projection. Compare raw A against tiled raw A to isolate this change. All 48 marked pairs were processed. The lesion denominators below use 30 blast-positive pairs. The 894 screen was not tiled.

| Grid | Tiny | Small including tiny | Larger | All | Pooled IoU | Boundary F1 | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|
| 128 raw → tiled | 2 → 9 / 52 | 27 → 31 / 116 | 40 → 17 / 104 | 67 → 48 / 220 | 30.80 → 11.49% | 52.43 → 34.22% | 129 → 181 |
| 512 raw → tiled | 1 → 10 / 67 | 20 → 37 / 133 | 40 → 17 / 106 | 60 → 54 / 239 | 30.62 → 12.44% | 44.44 → 31.51% | 1140 → 274 |

At 512, raw tiny contacts rise from 6 to 23 and strict matches from 1 to 10, losing the old hit and gaining ten. Seven gains are on PS78, three on PS77. The raw larger-target comparison loses 24 prior identities and gains one. Native foreground recall falls from 32.43% to 12.71%. Raw unmatched counts include many single pixels. The original has 932 and tiled has 22. Actual native reference areas span 3–63 pixels for tiny, 3–491 for all small, and 531–105,714 for larger targets.

Per-region peak scores and matches (local) · Size totals (local) · Component metrics (local) · Photo dimensions (local) · [Map generator](../zoom.py) · [Scoring](zoom_score.py)

## Retrospective add-only test

After seeing those results, we tested a single supplementary rule with no threshold sweep. Preserve the combined mask and its 128 alert. Only on already alerting photos, append separate tiled components at 0.90, smaller than 32 pixels at 128 or 512 pixels at 512. Ignore any component intersecting the old mask or its eight-neighbor dilation. Twenty-eight blast images and one brown-spot image were eligible. The rule changed no alert on the 48 pairs and no brown-spot mask. This cannot establish a screen improvement.

| Grid | Small | Tiny | Splits | Merges | Unmatched | Unmatched singletons | Boundary F1 | IoU |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 | 34 → 42 | 3 → 11 | 17 → 20 | 7 → 7 | 107 → 144 | 0 → 15 | 53.03 → 53.70% | 31.05 → 31.17% |
| 512 | 26 → 36 | 2 → 11 | 16 → 19 | 10 → 11 | 127 → 210 | 0 → 8 | 47.02 → 47.76% | 32.24 → 32.33% |

All previous combined matches survived. All gains came from PS77 and PS78. The 512 run added 93 components across 16 photos. Of these, 63 fell entirely outside marked areas. Of 2,721 added pixels, 1,002 were inside and 1,719 outside. One new prediction covered parts of PS78 #32 and #33 without touching any original prediction. At 128, 23 of 45 additions fell entirely outside annotations.

The two photos responsible for every strict add-only gain have original dimensions of 1440×1080 and 3264×2448. Across all 48 pairs, 45 require interpolation along at least one axis at 1024. Only PS77, PS78 and RB11 have at least 1024 pixels along both axes, and they contain 61 of 67 tiny references. Scale and source are therefore confounded. Detailed crops help localize tiny targets on particular high-resolution samples. Existing evidence supports testing detail crops alongside full-frame context in training, while this inference rule introduces many extra components and has no basis for replacing the default.

Added components (local) · All paired region changes (local) · Both grids (local) · Counts by label (local) · [Rule](add_only.py)

