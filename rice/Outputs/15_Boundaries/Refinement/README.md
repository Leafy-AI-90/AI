# Spatial refinement and false-alert checks

**Keep A_filtered.** The combined rule improved contour agreement within tolerance and reconnected fragments. It also joined two separate reference lesions and lost four previous small matches at 512, including one tiny lesion. Its color veto changed none of the 894 screening decisions.

[Inference code](refine.py) · [Color measurements](pigment.py) · [Protocol](protocol.md) · Frozen hashes (local) · Independent metrics (local) · Screening (local)

## Results on the reused benchmark

Each row compares against A_filtered on the same 30 blast masks. Native means the 512 grid. Contour F1 uses one-pixel inner edges and a distance tolerance of one pixel at 128 and four pixels at 512.

| Grid | Rule | Contour F1 | Mask IoU | Splits | Merges | Unmatched | Small hits | Lost small |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | A_filtered | 52.31% | 30.79% | 19 | 6 | 117 | 27/116 | 0 |
| 128 | A_full | 52.90% | 30.91% | 17 | 7 | 107 | 29/116 | 1 |
| 128 | B_joint | 52.89% | 30.91% | 17 | 7 | 109 | 27/116 | 3 |
| 512 | A_filtered | 45.71% | 31.62% | 17 | 8 | 136 | 23/133 | 0 |
| 512 | A_full | 46.01% | 31.65% | 14 | 9 | 125 | 22/133 | 2 |
| 512 | B_joint | 45.95% | 31.65% | 14 | 9 | 125 | 20/133 | 4 |

All three retained the same 452 of 474 blast-labelled flags and 115 of 420 healthy-labelled flags. B_joint reduced native splits by three and unmatched predictions by eleven. Its native exact-edge F1 fell from 7.75% to 7.58%, and enclosed holes rose from five to seven. More accurate outlines at a four-pixel tolerance can coexist with poorer exact alignment.

**Why prior matches disappeared.** Each lost B_joint region still had at least as many correctly covered pixels as before. The expanded predicted area reduced IoU. On both grids RB13 regions 6 and 7 merged into one prediction. At 512, RB13 tiny target 3 gained coverage from 38 to 57 of 62 pixels, but best IoU fell to 0.4914. The other losses at 512 were PS77 region 9 and PS78 region 4. The 128 losses were PS78 region 4 and RB13 regions 4 and 7. Reference-level changes (local) and merged pairs (local) contain the identity checks.

**Ablations.** A_recover gained three small matches at 128 without losing a previous match there. Unmatched predictions fell from 117 to 115, contour F1 rose to 52.76% and IoU reached 30.93%. At 512 it exchanged one previous small match for another and increased holes from 5 to 19. Edge trimming alone retained all earlier matches but decreased pooled IoU. Bridging alone reduced native splits from 17 to 14 and created the extra merge. No refinement demonstrated simultaneous no-loss gains across both grids. All ablations were diagnostic.

## Rules

The [refine function](refine.py) accepts a decoded PIL image, raw A and context probability arrays of size 512 and 256, and an optional B probability array at 512. It starts from the existing A_filtered mask. When B is present, spatial support uses the arithmetic mean of A and B. Both grids use the earlier pixel-center probability projection. The alert threshold stays at eight connected pixels on the 128 grid.

- **edges** trims weak outer pixels of components at least 48 legacy pixels in area, scaled by 16 for the native grid. At least 60% of each component must reach 0.99 confidence. At 128, a pixel below 0.95 with up to five active positions in a 3×3 window can be removed. At 512 the limits are 0.99 and eight. Skip any cut removing more than 15% or disconnecting the component.
- **bridge** considers a small fragment near exactly one equal or larger neighbor. Strong fragments over four legacy pixels are protected when their peak exceeds 0.997. Fragments above 20 legacy pixels never initiate a link. A closing radius of one pixel at 128 or eight at 512 proposes a path. Only connected paths supported at 0.65 that reach both endpoints and avoid third regions are added. Fill small enclosed holes with a single surrounding component, requiring mean confidence of 0.65 for holes larger than one legacy pixel.
- **recover** runs on previously alerted frames with nonempty masks. Expand weak seeds up to eight legacy pixels in area and below 0.985 peak A probability into connected 0.65 support. Cap growth and reject contact with another prediction. Separate islands below 24 legacy pixels require both local 0.80 confidence and 0.90 context evidence. This step can introduce holes after the bridge stage.
- **full** applies trimming, bridging and recovery in order. It restores the previous 128 mask if the alert would change. Each separate spatial ablation has the same guard. **free** omits this safeguard on the combination.
- **suppress** vetoes an already alerted frame only if every raw A alert component is at most 48 legacy pixels and shows little evidence of warm pigment, shadow or darkening. It abstains without nearby green tissue. **joint** adds this veto to full. A retained alert does not guarantee unchanged segmentation.

## Development and orientation correction

The separate (local) and combined (local) sweeps used A only and 13 development blast photos. A 0.65 bridge floor reduced splitting without the additional merges observed at lower support. A strong-core cutoff of 0.60 retained earlier matches while improving both pooled IoU and tolerance F1. A and B were replayed together only after the spatial freeze. Development totals (local) include a repeated A_filtered reference under each arm, individual records (local) include the 17 development brown-spot photos. The B column's filtered reference in these development files always means the shared A starting mask.

| Development grid | Rule | Contour F1 | IoU | Splits | Unmatched | Small hits | Lost hits |
|---|---|---:|---:|---:|---:|---:|---:|
| 128 | A_filtered | 67.64% | 52.85% | 4 | 36 | 9 | 0 |
| 128 | A_full | 68.71% | 53.18% | 3 | 31 | 11 | 0 |
| 128 | B_joint | 68.72% | 53.19% | 3 | 31 | 11 | 0 |
| 512 | A_filtered | 58.10% | 52.98% | 4 | 42 | 9 | 0 |
| 512 | A_full | 59.51% | 53.14% | 3 | 35 | 12 | 0 |
| 512 | B_joint | 59.55% | 53.16% | 3 | 35 | 12 | 0 |

**Corrected raw training vetoes were 11/45 healthy alerts**, all 11 from 41 Islam alerts and zero from four AACS alerts. The initial color audit (local) compared one image, AACS095, to an incorrectly oriented map because the photo had EXIF orientation 6 and the original check omitted the transpose used by [training preprocessing](../Training/prepare.py). The [post-lock replay](align.py) applied the same orientation rule to all extra training inputs with alerts. Only AACS095 changed. Its initial veto was invalid, so the archived lock's diagnostic total of 12 is superseded by the aligned rows (local) and corrected counts (local). The frozen inference, model and benchmark remain unchanged. All 163 raw training blast or approved alerts and 13 development blast alerts survived. The development set contains no healthy photos. Raw training vetoes can overlap earlier A_filtered guards, so they do not measure incremental screen gains.

## Run and verify

From the Leafy AI project root in PowerShell, use the explicit experimental path with an existing input and an unused output PNG.

```powershell
.\Outputs\15_Boundaries\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\mask.png" -Model A -Mode full -Grid 512
```

For B_joint use `-Model B -Mode joint`. The [shared predictor](../Training/live.py) supplies both A and B and the older context model. For the historical screen use `-Decode screen -Grid 128`. All seven modes can also be requested at once with `variants(im,a,c,new=None,side=512)`. Inputs are pixels and probabilities only.

[Development replay](audit.py) checks source hashes, synthetic bridge, hole, recovery and connectivity cases, direct inference and unchanged protected alerts. Recorded timing (local) was 2.11 seconds for 120 calls covering all seven modes across 30 development photos, two grids and two arms, excluding network inference, mask scoring and startup. Hardware load affects this timing.

```powershell
$py = ".\PostTraining\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps"
$env:OPENBLAS_NUM_THREADS = "1"
$env:HF_HUB_OFFLINE = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$dir = ".\Outputs\15_Boundaries\Refinement"
& $py "$dir\audit.py"
& $py "$dir\align.py"
```

Replay requires the existing training and development caches, prior rounds, and the local Rice_handoff.zip archive. For a fresh reproduction of the original search use an isolated project copy and run check_pigment.py, trials.py, combined.py and freeze.py in that order, then audit.py and align.py. The freeze script refuses to overwrite the lock.
