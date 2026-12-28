# Rice blast | Training from reviewed false alarms

**None of the eight locked photo rules met the retention goal.** They cleared at most 3 of 11 reserved false alarms and each lost 2–9 prior blast alerts. A later calibration cleared one reserved false alarm while retaining all prior blast alerts on the same data. The [operational default](../17_Multiscale/selected.json) stays A_filtered. The comparison uses [joint_veto](../21_Joint_Challenge/README.md).

Comparison and changed IDs (local) · [Split and training checks](Split/README.md) · Original decisions (local) · [Audit script](Split/compare_all.py)

## Review queues

- **Trace 92 regions on 70 healthy-labelled photos (local)**. The 8 Unsure cases appear first, followed by 84 Possible lesion cases. Trace visible boundaries only. The pink alert locates each region. Use Unsure if the mark extends beyond the crop. Use **Export JSON** to save the work. Regions (local) · Photos (local)
- **Check 15 blast-labelled photos and 19 original triggers (local)**. At least one locked rule dropped each photo. Assess visibility anywhere on the original and overlap at each trigger separately. A lesion elsewhere can give different answers. Use **Download decisions** before closing the tab to save a CSV. Photos (local) · Triggers (local)

These queues contain no inferred lesion outlines. The source labels apply to photos. The earlier review recorded judgments about triggers, without confirming a diagnosis.

## Locked photo results

Counts are **alerts remaining**, except for the blast loss column. Reserved covers the eleven audit photos where every trigger was marked No lesion. Possible, mixed and unsure cover all 70 protected review photos, including 15 in the audit. Historical healthy counts are **contaminated by training** and include ambiguous cases.

| Rule | Reserved /11 | Blast /474 | Blast lost | Possible /40 | Mixed /26 | Unsure /4 | Historical healthy /420 |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint_veto | 11 | 451 | 0 | 40 | 26 | 4 | 108 |
| [Local colour](Training/README.md) | 8 | 442 | 9 | 31 | 22 | 2 | 81 |
| [Conservative](Training/fallback.md) | 9 | 447 | 4 | 37 | 26 | 4 | 99 |
| [Edge](Edge/README.md) | 11 | 448 | 3 | 40 | 26 | 3 | 104 |
| [Shape](Shape/README.md) | 9 | 447 | 4 | 39 | 26 | 4 | 100 |
| [Context](Context/README.md) | 9 | 449 | 2 | 39 | 25 | 3 | 99 |
| [Safe](Safe/README.md) | 10 | 445 | 6 | 39 | 26 | 2 | 93 |
| [Global](Global/README.md) | 8 | 445 | 6 | 35 | 24 | 4 | 93 |
| [Deep](Deep/README.md) | 9 | 448 | 3 | 36 | 25 | 3 | 91 |

Conservative applies a prespecified stricter cutoff to Local colour. All 312 previously quiet photos stayed quiet. Archive alerts stayed at 17/17 blast and 3/11 healthy. The 48 mask pairs retained 28/30 blast and 1/18 brown spot alerts. Predictions and matched lesion identities were identical on both grids. Each strict match requires at least 0.50 intersection over union in a one-to-one pairing.

| Grid | Tiny matches | Small including tiny | Larger |
|---|---:|---:|---:|
| 128 | 7/52 | 39/116 | 41/104 |
| 512 | 6/67 | 33/133 | 40/106 |

[Regions](Regions/README.md) filters individual review triggers. It retained all photo alerts and left final segmentation unchanged. On the 26 audit photos it removed 5 of 30 No lesion triggers, 2 of 14 Possible lesion triggers and 1 of 3 Unsure triggers. Removing protected marks failed the review criterion.

## How much could tightening alone achieve?

With all guards fixed, each photo rule vetoes only below its cutoff. Among its actual vetoes, count reserved false alarms scoring strictly below the first prior blast or protected review veto. Ties cannot be separated. This gives an **in-sample upper bound** with no change to the saved models.

- Global and Deep could each clear at most **1/11**, the same Healthy0555 (local). Their first protected vetoes were Rifat0572 and Rifat0696 respectively.
- Local colour, Conservative, Edge, Shape, Context and Safe could each clear **0/11**.

## Exploratory checks after seeing outcomes

Both checks reuse the data that informed their design. They provide no independent evidence of improvement.

- [Global calibration](Global_calibrated/README.md) set the cutoff at 90% of the minimum score among eight eligible prior blast alerts. Fixed rules protected the other 443. This preserves all 451 by construction. Only Healthy0555 cleared, leaving 10/11 reserved alerts, all 70 protected alerts and 107/420 historical healthy alerts. Mirroring or recompressing Healthy0555 (local) sometimes removed the baseline alert itself.
- [Three-way agreement](Consensus/README.md) requires Local colour, Global and Deep all to veto. It leaves 9/11 reserved alerts and 451/474 blast alerts. It also clears two training photos and two protected Possible lesion photos, Healthy0122 (local) and Healthy0367 (local). Historical healthy alerts fall to 102/420.

## What entered training

The verified export (local) contains 102 No lesion, 84 Possible lesion and 8 Unsure decisions across 108 photos. The [split](Split/split.py) groups suspected duplicates and reserves 26 photos. Of 38 unanimous No lesion photos, 11 are reserved and one shares a group with a mixed photo. The 26 training photos (local) supply 46 approved regions covering 1,443 pixels at 128. Local context and whole-photo features can use other pixels without assigning them negative labels.

The positive examples come from earlier training pools. Safe (local) also uses 15 earlier development photos. No current evaluation photo entered a positive training pool. The 970-row manifest (local) includes training diagnostics. Later designs reused audit outcomes, so the reserved set measures performance on these earlier alerts only.

[Comparison code](Split/compare_all.py) checks model and score digests, fit records, photo and trigger identities, masks, matched references, both review queues and the default selection. It rebuilds comparison.csv (local) from saved outputs. Run from the project root.

```powershell
$env:PYTHONPATH = 'RicePilot/Training/.deps'
.\PostTraining\.venv\Scripts\python.exe -B .\Outputs\24_Vetted_Training\Split\compare_all.py
```
