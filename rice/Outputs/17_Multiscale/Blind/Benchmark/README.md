# Additional alert veto · Exploratory result

**The extra rule reduced alerts on the healthy-labelled screen without losing a previously flagged blast photo.** Healthy alerts changed from 111 to 108 of 420. Blast alerts changed from 451 to 451 of 474. The original joint comparison and [selected default](../../selected.json) remain unchanged.

The additional module was developed separately after the main experiment. Its runtime file was hash-locked before comparative scoring. This tests a supplemental veto on reused photos. It is outside the primary decision rule. Only a prior joint alert can be removed. No mask is enlarged.

| Decision | Before | After | Removed |
|---|---:|---:|---:|
| Healthy alerts | 111 | 108 | 3 |
| Blast alerts | 451 | 451 | 0 |
| External healthy alerts / 23 | 2 | 2 | 0 |

**Healthy alerts removed.** Healthy0116 (green), Healthy0191 (unsupported), Healthy0228 (unsupported)

**Blast alerts removed.** None

The unsupported rule requires weak aligned 256 support and little red color. The green rule checks for uniformly green-dominant evidence. These visual checks cannot distinguish every ambiguous or early mark.

## Mask-level effects

The gate uses the joint 128 alert for both grids. If it vetoes the image, both masks become empty. Native and projected counts use the same 30 blast annotations, with 18 additional brown-spot challenges assessed separately. The comparison removed 0 alerts among all 48 pairs.

| Rule | Grid | All hits | Small | Tiny | Splits | Merges | Unmatched | IoU % | Boundary F1 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 128 | 67 | 27 | 2 | 19 | 6 | 117 | 30.787 | 52.305 |
| combined | 128 | 75 | 34 | 3 | 17 | 7 | 107 | 31.052 | 53.033 |
| joint | 128 | 80 | 39 | 7 | 19 | 6 | 121 | 30.959 | 53.001 |
| extra_veto | 128 | 80 | 39 | 7 | 19 | 6 | 121 | 30.959 | 53.001 |
| A_filtered | 512 | 63 | 23 | 2 | 17 | 8 | 136 | 31.617 | 45.713 |
| combined | 512 | 68 | 26 | 2 | 16 | 10 | 127 | 32.238 | 47.024 |
| joint | 512 | 73 | 33 | 6 | 19 | 8 | 142 | 32.068 | 46.957 |
| extra_veto | 512 | 73 | 33 | 6 | 19 | 8 | 142 | 32.068 | 46.957 |

[Main study](../../README.md) · [Rule](../veto.py) · [Test plan](protocol.md) · Hash lock (local) · Photo decisions (local) · Control comparisons (local) · Mask flags (local) · Region retention (local) · Metrics (local) · External photos (local) · [Rebuild](run.ps1)
