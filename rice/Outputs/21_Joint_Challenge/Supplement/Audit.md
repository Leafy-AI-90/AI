# Independent supplementary audit

**Tile improved tiny matches on PS78 alone. Persistence removed no alert.** Healthy flags remained 108/420 and blast flags 451/474 with exactly the same IDs. Unmatched predictions increased. The supplementary result fails the locked objectives and acceptance rules.

## Repeat support

Both new A views preserve the entire photo at 494 and 471 pixels with different padding offsets. Each original A pixel at or above 0.90 maps by its center into the resized content. A ±3 pixel search excludes padding. One qualifying location in either view protects the whole frame. All 608 prior alerts across 970 photos were eligible and all survived. This includes the previous 17 blast and three healthy flags in the 28-photo archive comparison.

Among Rifat alerts, the lowest peak was 0.9604 for blast and 0.9473 for healthy. The median share of core pixels repeating in both views was 98.91% and 96.60%, respectively. A blast alert had the higher peak in 67.0% of cross-label pairs with half credit for ties. The two groups overlap. Every peak exceeded the fixed 0.90 threshold. Repeated responses to a single photo do not independently validate a lesion. Support distributions (local)

## Mask changes

Only PS77, PS78 and RB11 met the alert and 896-pixel short-side requirements among 48 mask pairs. The first field uses upright 1024 tiling. The second rotates a 1152 canvas, blends nine overlapping windows, undoes the rotation and integrates by area. Both fields use the same A weights. Support matching requires 0.60 IoU and a shared 0.99 peak before applying further geometry and color checks. Each output grid accepts additions separately.

| Grid | Tiny before → after | Small before → after | Larger retained | Unmatched before → after |
|---|---:|---:|---:|---:|
| 128 | 7 → 8 of 52 | 39 → 40 of 116 | 41/41 | 121 → 122 |
| 512 | 6 → 8 of 67 | 33 → 35 of 133 | 40/40 | 142 → 144 |

No previously matched ID was lost. On PS78, 128 reference 1 had a two-pixel exact match. At 512, references 1 and 29 had 23 and 44 pixels with IoUs of 0.633 and 0.727. These are grid-specific counts. PS78 also had a one-pixel addition at 128 and a 23-pixel addition at 512 without reference overlap. PS77's 40-pixel addition shared 38 pixels with 76-pixel reference 15. IoU was 38/78 = 0.487, below 0.50. Of 140 new pixels at 512, 97 fell inside annotations and 43 outside. Every addition (local)

## Scope

[Verification code](audit.py) checked the locks, development rosters, archived control IDs, per-image threshold decisions, reported tile geometry, assembly of both grids and preservation of existing components. It rescored all eight mask series (local) against source labels, including each reference identity and boundary metrics. It used the saved scores and masks. The raw repeat fields and rotated evaluation fields were not archived for pixel-level replay. No model was rerun or tuned.

No evaluation fitting was apparent in the supplied development paths. Tile development used Joint before the later veto and per-reference best overlap. The final comparison used joint_veto and one-to-one assignment. Reuse of earlier evaluation cohorts and concentration on one photo limit claims on new samples.
