# Photo split and independent checks

Negative regions (local) · All photo roles (local) · Split counts and digests (local) · Training checks (local) · [Residual false alarms at 0.25](residual_approved.md)

## What was held back

The original review contains 194 triggers on 108 photos. The three [known or suspected overlapping pairs](../../22_FP_Review/Audit/duplicates.md) share the lower image ID. The first 26 of 105 groups ordered by ascending SHA-256 of UTF-8 `Leafy24:` plus group ID form the audit. These groups contain 26 photos. This rule uses neither decisions nor new scores. The three exact copies outside the screen are absent from the manifest.

Only groups outside the audit with every region approved and no notes qualify. Of 38 unanimously approved photos, 11 belong to the audit and one, Healthy0393, shares a group with mixed Healthy0269. The remaining 26 supply 46 negative examples covering 1,443 reviewed 128-grid pixels. All other pixels are unlabeled. The verifier uses neighboring color as a feature. It has one training target per trigger. Paths in train.csv are relative to [the review](../../22_FP_Review/).

The 970-row manifest (local) includes the training rows for diagnostics. The 56 excluded flagged photos, 312 previously quiet healthy-labelled photos, 474 blast-labelled photos, 48 mask pairs and 28 archive checks are outside training. The 394 nontraining healthy-labelled photos are selected by earlier model alerts and review decisions. They cannot establish a population false-alarm rate. A previous screen selected the 26 audit cases, so this is an internal audit of alerted cases. The **full historical Rifat screen is contaminated after adaptation**. Source labels do not confirm disease. The audit becomes development evidence for later designs influenced by these results.

## Training audit

All 164 replay photos (local) come from Round 17 fit groups, disjoint from its development groups. Their IDs and decoded RGB digests have zero matches to the 970 manifest entries. Journal canonical IDs are disjoint where available. This does not establish independent leaves or capture sessions.

All 32,243,712 RGB channel values reconstructed from the cache agree exactly with original EXIF-corrected images resized to 512 and averaged in 2 × 2 blocks. All 164 positive masks agree with nearest-neighbor resizing. An independent score calculation from fresh decodes matches all 735 logged scores within 0.000001. Calibration uses only the 26 training negatives.

**Support geometry differs.** The 689 positive examples use annotation components. At inference the verifier sees predictions expanded from 128 to 256. Of the positive training masks at 256, 688 have boundaries that cannot come from that block expansion and 111 occupy fewer than the minimum 32 cells of an inference trigger. Color and edge contrast can therefore differ, especially on tiny marks. Scores are not calibrated disease probabilities.

## Paired checks for the original verifier

| Photo cohort | N | joint_veto | Primary 0.25 | Fallback 0.10 |
|---|---:|---:|---:|---:|
| Audit, every trigger approved | 11 | 11 | 8 | 9 |
| Audit, every trigger a possible lesion | 5 | 5 | 3 | 5 |
| Audit, mixed or unsure | 10 | 10 | 10 | 10 |
| Training, diagnostic only | 26 | 26 | 18 | 22 |
| Historical healthy, contaminated | 420 | 108 | 81 | 99 |
| Rifat blast | 474 | 451 | 442 | 447 |
| Archive healthy | 11 | 3 | 3 | 3 |
| Archive blast | 17 | 17 | 17 | 17 |

Both cutoffs lose prior blast alerts. The fallback also clears three excluded photos where the reviewer marked every trigger as a possible lesion. Both use one whole-photo veto across both grids. All 48 mask pairs retain the baseline predictions. Strict small hits remain 39/116 and 33/133, including 7/52 and 6/67 tiny hits, respectively. These checks compare both predictions and reference identities with Round 21. They do not establish transfer to other photos.

Primary cohorts (local) · Fallback and lost IDs (local) · Reviewed regions (local) · Mask checks (local) · Residual CSV (local)

## Replay

Run in the project root with the original local archive and saved study files. The scripts write only this folder. Regenerating the fixed manifests should reproduce the hashes in the training lock.

```powershell
$env:PYTHONPATH = 'RicePilot/Training/.deps'
foreach ($stage in 'split','overlap','parity','verify','fallback') {
    & .\PostTraining\.venv\Scripts\python.exe -B ".\Outputs\24_Vetted_Training\Split\$stage.py"
    if ($LASTEXITCODE) { throw $stage }
}
```
