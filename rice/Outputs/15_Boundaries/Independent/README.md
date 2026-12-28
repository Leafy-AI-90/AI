# Independent spatial and alert checks

**The combined rule improved the totals but merged neighboring lesions.** It reduced healthy alerts from 115 to 113, kept all 452 previous blast alerts and raised small matches from 27 to 34 at 128 and from 23 to 26 at 512. It lost one earlier match at 128 and two at 512. **Suppression alone** removed the same two healthy alerts, with all 96 paired masks identical to A_filtered. Both are optional research modes. The original default (local) remains A_filtered.

Review gains, merges and healthy suppressions (local) · [Independent audit](Audit.md) · [Predictor guide](PREDICT.md) · [Optional predictor](predict.ps1) · 145 historical and current configurations (local)

Two separate developers used training and development data to lock their modules before independent scoring. The evaluator reused the [same fixed rules](../Benchmark/protocol.md) and cohorts. This follow-up began after the original comparison, so even a favorable result requires independent confirmation.

[Primary study](../README.md) · [Follow-up protocol](protocol.md) · Module hashes (local) · [Spatial rule](Spatial/spatial.py) · [Suppression rule](Healthy/veto.py) · [Scoring](compare.py)

## Run a research mode

From the Leafy AI project root, use a local image and an unused PNG output path. The screen result always uses the 128 grid. The returned mask defaults to 512. The third mode, spatial, applies only the boundary changes.

~~~powershell
.\Outputs\15_Boundaries\Independent\predict.ps1 -Mode combined -Image ".\leaf.jpg" -Output ".\combined.png"
.\Outputs\15_Boundaries\Independent\predict.ps1 -Mode suppress -Image ".\leaf.jpg" -Output ".\suppressed.png"
~~~

The review (local) displays 48 paired examples and two healthy-labelled photos with no reference masks. Buttons zoom to particular gains or merges and to the largest suppressed 128 component. Use the change view for added and removed prediction pixels.

## What each method changes

- **Spatial.** The method averages the incumbent and boundary model confidence maps. It compares local color with the surrounding leaf, adjusts edges, grows small regions and bridges short gaps where both sides have support. It can add compact regions where the two scales agree and fills small enclosed holes. If this would change the original 128 alert, it restores the original mask on that grid.
- **Suppress.** A classifier trained on 315 marked and 133 healthy regions uses local texture, color and confidence relative to the surrounding leaf. For small uncertain alerts, 400 shallow randomized decision trees vote on each region. A single eligible region reaching 0.35 protects the entire image. The score does not establish disease probability.
- **Combined.** The same veto on A_filtered can remove a photo alert and blank both output grids. Otherwise the spatial rule supplies the mask.

The comparison table (local) includes all 142 existing entries plus these three configurations prefixed independent15_. Some configurations share the same network. Empty cells are unmeasured values.

## Alert and lesion identities

Each cell with parentheses gives the final count, added identities and lost identities against A_filtered. Lower is better for healthy alerts, higher for blast alerts and matched regions. Tiny is a subset of small.

| Method | Healthy / 420 | Blast / 474 | Small 128 / 116 | Small 512 / 133 | Tiny 128 / 52 | Tiny 512 / 67 | External healthy / 23 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 115 (+0/−0) | 452 (+0/−0) | 27 (+0/−0) | 23 (+0/−0) | 2 | 2 | 0 |
| spatial | 115 (+0/−0) | 452 (+0/−0) | 34 (+8/−1) | 26 (+5/−2) | 3 | 2 | 0 |
| suppress | 113 (+0/−2) | 452 (+0/−0) | 27 (+0/−0) | 23 (+0/−0) | 2 | 2 | 0 |
| combined | 113 (+0/−2) | 452 (+0/−0) | 34 (+8/−1) | 26 (+5/−2) | 3 | 2 | 0 |

- **spatial** — healthy flags did not fall, prior small matches lost, new merged regions.
- **suppress** — small counts did not improve at both resolutions, contour F1 did not rise at both resolutions, native fragmentation criterion missed.
- **combined** — prior small matches lost, new merged regions.

The [healthy filter](Healthy/README.md) removed Healthy0058 and Healthy0238 and introduced no new alert. This changes the healthy alert rate from 27.38% to 26.90%, a reduction of 0.48 percentage points. Healthy0058 had a maximum region vote of 0.33658, close to the 0.35 cutoff. Two changes on a reused screen provide weak evidence of a field benefit.

## Boundaries and fragmentation

Precision, recall and boundary F1 use the fixed contour tolerance of 1 pixel at 128 and 4 at 512. IoU and contour values are percentages. New pairs count distinct annotated pairs newly touched by the same prediction. Pixels lost and gained refer to correct foreground coverage on the 30 blast mask pairs.

| Method | Grid | IoU | Precision | Recall | F1 | Splits | Merges | New pairs | Unmatched | Singles | Holes | Pixels lost | Pixels gained |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 128 | 30.787 | 69.284 | 42.011 | 52.305 | 19 | 6 | 0 | 117 | 0 | 4 | 0 | 0 |
| spatial | 128 | 31.052 | 68.516 | 43.258 | 53.033 | 17 | 7 | 1 | 107 | 0 | 2 | 129 | 233 |
| suppress | 128 | 30.787 | 69.284 | 42.011 | 52.305 | 19 | 6 | 0 | 117 | 0 | 4 | 0 | 0 |
| combined | 128 | 31.052 | 68.516 | 43.258 | 53.033 | 17 | 7 | 1 | 107 | 0 | 2 | 129 | 233 |
| A_filtered | 512 | 31.617 | 57.178 | 38.078 | 45.713 | 17 | 8 | 0 | 136 | 0 | 5 | 0 | 0 |
| spatial | 512 | 32.238 | 56.899 | 40.069 | 47.024 | 16 | 10 | 2 | 127 | 0 | 8 | 799 | 4407 |
| suppress | 512 | 31.617 | 57.178 | 38.078 | 45.713 | 17 | 8 | 0 | 136 | 0 | 5 | 0 | 0 |
| combined | 512 | 32.238 | 56.899 | 40.069 | 47.024 | 16 | 10 | 2 | 127 | 0 | 8 | 799 | 4407 |

Spatial processing accounts for all mask changes on the paired images. The 512 boundary recall improvement came with slightly lower precision. Exact boundary F1 improved from 7.751% to 8.196% at 512 and from 25.730% to 26.916% at 128. Native holes increased from five to eight. Correctly covered native pixels rose by 3,608 in total, while 799 earlier correct pixels were removed and 4,407 newly covered. Extra predicted pixels outside reference masks rose from 29,599 to 31,346. Three existing native splits resolved and two new splits appeared. Unmatched predictions include poorly aligned regions and extra segments.

## Small-target changes

| Method | 128 | 512 |
|---|---|---|
| spatial | +Blast/BLAST2_012.jpg #13, +Blast/BLAST2_031.JPG #9, +PS79 #4, +PS79 #12, +PS81 #7, +PS81 #8, +RB11 #5, +RB13 #3 (tiny), −RB13 #7 | +Blast/BLAST2_012.jpg #13, −Blast/BLAST2_031.JPG #3, +Blast/BLAST2_031.JPG #9, +PS79 #12, +PS81 #7, +PS81 #8, −RB13 #7 |
| suppress | unchanged | unchanged |
| combined | +Blast/BLAST2_012.jpg #13, +Blast/BLAST2_031.JPG #9, +PS79 #4, +PS79 #12, +PS81 #7, +PS81 #8, +RB11 #5, +RB13 #3 (tiny), −RB13 #7 | +Blast/BLAST2_012.jpg #13, −Blast/BLAST2_031.JPG #3, +Blast/BLAST2_031.JPG #9, +PS79 #12, +PS81 #7, +PS81 #8, −RB13 #7 |

The only lost matches occurred where previously separate annotated regions shared a prediction. RB13 regions 6 and 7 merged on both grids and BLAST2_031.JPG regions 1 and 3 merged at 512. No prior tiny or larger target lost a match. Across all sizes, 128 matches rose from 67 to 75 of 220 (+9/−1), while 512 matches rose from 63 to 68 of 239 (+7/−2).

The two higher lesion counts include gains and losses. All 452 earlier blast photo alerts were retained. No cutoff or model changed after scoring. Screen labels do not establish correct localization. The reused external healthy sample checks false alerts only.

All metrics (local) · Both grids (local) · Image rows (local) · Target changes (local) · All targets (local) · Screen changes (local) · All screen flags (local) · External flags (local) · Merge pairs (local) · Masks (local) · Validation record (local) · Runtime (local) · [Reproduce](run.ps1)

Predictor parity (local) recorded zero differing pixels across 30 comparisons on five examples. Eighteen comparisons used archived masks. The twelve healthy checks used cached-map replay, including six checked against screen counts and alerts.

Live predictor checks (local) · Spatial development record (local) · Healthy development record (local)
