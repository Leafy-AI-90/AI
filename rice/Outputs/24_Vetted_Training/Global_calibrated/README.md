# Exploratory Global cutoff on the current sample

**One fewer reviewed false alert. No independent validation.** Of 970 paired photos, only Healthy0555 changed. The earlier Global run at 0.02 remains rejected, with six lost screen Blast alerts and seven lost ambiguous or possible alerts. This separate experiment changed only the cutoff. No weights, guards, existing runs or deployed defaults were changed.

The model, calibration approach and 10% margin were chosen after inspecting historical and reserved results. Both the historical screen and former audit are development data for this experiment. The single gain is descriptive. Retaining 451 prior screen Blast alerts is guaranteed by construction on these scores and provides no estimate of future sensitivity.

## Arithmetic and scope

Only screen photos labeled Blast and active under joint_veto contributed to the cutoff. Existing rules protected 443 of 451. The remaining eight were eligible under the frozen Global guards. The smallest eligible score, 0.0018283712191076312 on Rifat0572, multiplied by 0.90 gives **0.001645534097196868**. The threshold uses no negative scores in its arithmetic. The post hoc choice of approach and margin still uses information from those results.

For an active baseline alert the original Global guards run first. An eligible photo is cleared only when its whole-photo score is strictly below the cutoff. The score is a ranking value. Inference uses no ID rules or review records. An accepted veto zeros both output masks. Other photos retain the baseline masks.

| Current-sample group | Original alerts | Calibrated alerts |
|---|---:|---:|
| Screen Blast, 474 photos | 451 | 451 |
| Screen labeled Healthy, 420 photos | 108 | 107 |
| Of these, 38 unanimous false alerts | 38 | 37 |
| Of those 38, 11 formerly reserved | 11 | 10 |
| Mixed, hold or possible cases, 70 photos | 70 | 70 |
| Benchmark Blast, 30 photos | 28 | 28 |
| Benchmark Brownspot, 18 photos | 1 | 1 |
| Archive Blast, 17 photos | 17 | 17 |
| Archive Healthy, 11 photos | 3 | 3 |

The screen subsets overlap. A source label of Healthy alone does not establish a false alert. Healthy0555-R01 was the one cleared review region. Benchmark masks matched bit for bit across all 48 photos at both grids. At 128 the same 80/220 lesions matched, including 39 small and 7 tiny. At 512 the same 73/239 matched, including 33 small and 6 tiny. Tiny is a subset of small.

## Boundary checks

Fresh inference from the original full-resolution RGB files gave the same decisions and masks as cached inference. The largest absolute score difference was below 6.23 × 10⁻¹⁰.

| Photo | Live score | Pixels at 128 | Pixels at 512 |
|---|---:|---:|---:|
| Healthy0555 | 0.0014332431 | 15 → 0 | 245 → 0 |
| Rifat0572 | 0.0018283718 | 17 → 17 | 274 → 274 |

The gain disappears if the margin reaches approximately 21.611%, because the cutoff then falls to or below the cached score of Healthy0555. A JPEG quality 95 re-encode preserved the incremental gain. With a horizontal mirror or JPEG at quality 90 or 85 the baseline already gave no alert on this photo. Rifat0572 remained active for all four variants. These are paired stress checks on two selected photos and provide no independent evidence of generalization.

## Reproduction and provenance

From this directory with the project environment, native originals, frozen models and map caches available, the commands below reproduce calibration, paired replay, live verification and single-image research inference. The last command requires an unused output path. Only the first three commands read experimental review or score records.

```powershell
./run.ps1 calibrate
./run.ps1 score
./run.ps1 verify
./run.ps1 predict -Image input.jpg -Output fresh.png -Grid 512
```

The original Global scores have SHA-256 `4c3d96363a30e6b2bcf01b0733904093167521443150c3976892f26a125dd1c1`. The unchanged Global weights have SHA-256 `cec29cebd1501554630e167ba91cc27e77abe7f5675abeefeb0ee1221bb23ed7`. The calibration manifest has SHA-256 `3e1f03943b09a18a7e61aa729cfe5ee279c40d2a7ba97b94346b75fe8863c49d`.

calibrated.json (local) records the purpose, cutoff, source hashes and scripts. scored.json (local) tracks paired outputs and changed benchmark pixels. verified.json (local) binds the live script and boundary checks to those records. summary.csv (local), changes.csv (local), retention.csv (local), live.csv (local) and robustness.csv (local) contain results. The tested masks are in Live (local).
