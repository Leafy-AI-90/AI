# Review alerts only

**Rejected for automatic use.** On the 26 reserved photos, the locked filter removed eight review components on six photos. Five were confirmed false alarms. Two were marked possible lesions and one was unsure. The prior photo decision survived on every one of 970 rows because the filter retains at least one complete trigger. It leaves all final segmentation masks unchanged. No operational settings changed.

## Review decisions

| Cohort | Confirmed false alarms left | Possible lesions left | Unsure left |
| --- | ---: | ---: | ---: |
| Reserved audit | 25/30 | 12/14 | 2/3 |
| Excluded flagged photos | 19/26 | 69/70 | 5/5 |
| Training, diagnostic only | 37/46 | — | — |

Among the reserved photos with every region approved, 17 of 20 false alarms remained. On mixed photos, 8 of 10 remained. The mixed photos also lost Healthy0154-R01 and Healthy0216-R01 (possible), and Healthy0576-R04 (unsure). Excluded photos lost Healthy0566-R03 (possible). The changes violated the protection requirement. No thresholds were changed after evaluation. The audit was drawn from prior alerts and cannot establish a population rate.

The Rifat blast screen lost 13 of 1,410 triggers across 11 photos. All 451 previously alerted photos remained positive out of 474. The healthy-labelled screen stayed at 108/420. Archive triggers stayed at 62 on 17 alerted blast photos and four on three alerted healthy-labelled photos. These labels cannot establish the correctness of individual alerts.

Paired review counts (local) · Removed regions (local) · Every region (local) · Photo flags and trigger counts (local)

## Independent target checks

The review queue uses eight-connected filtered 128-grid triggers of at least eight cells on joint_veto positives. For the 48 mask pairs we saved before and after triggers (local). At 512 each trigger cell maps to a 4 × 4 block. Any overlap counts as a touch. Strict matches use maximum summed IoU assignment and require IoU ≥ 0.5. Reference identities (local) use grid, photo and region. Counts below cover the 30 blast masks. No target lost all overlap or a strict review match. One larger annotation lost pixels. On Blast/BLAST2_040.jpg, reference 2, overlap fell from 94 to 79 pixels at 128 and from 1,543 to 1,295 at 512.

| Grid | Band | Reference count | Touch before → after | Strict before → after | Final segmentation hits |
| --- | --- | ---: | ---: | ---: | ---: |
| 128 | All | 220 | 117 → 117 | 62 → 62 | 80 |
| 128 | Small | 116 | 38 → 38 | 22 → 22 | 39 |
| 128 | Tiny | 52 | 0 → 0 | 0 → 0 | 7 |
| 512 | All | 239 | 118 → 118 | 58 → 58 | 73 |
| 512 | Small | 133 | 39 → 39 | 18 → 18 | 33 |
| 512 | Tiny | 67 | 1 → 1 | 0 → 0 | 6 |

Tiny is a subset of small. The queue already missed most tiny references before suppression. Only 25/39 and 19/33 small final segmentation hits had any trigger overlap before or after. None of the 7 and 6 tiny segmentation hits had trigger overlap. The export cannot replace the final segmentation. Retention by band (local) records all counts.

## Fit and replay

The locked classifier (local) combines local color contrast with Edge margin features. It uses 46 approved triggers on 26 training photos and 823 historical positive examples from 164 fit photos, including 418 proposals and 405 projected annotations. Features outside the region supply context only. Training used weighted logistic loss with a 2 to 1 positive class weight, extra weight on tiny targets, L2 regularization and 120 Adam steps. Training ledger (local) · Objective history (local)

An edge must meet the Edge margin tests and have at least 3% dark or 2% brown cells. No positive replay examples passed this appearance guard. The fitted cutoff therefore uses the cap of 0.20. Only eligible regions scoring below it can be removed. If all qualify, the highest scoring region stays. Scores do not estimate disease probability. The fit guards proved insufficient on the audit.

The [comparison](compare.py) checks hashes and frozen control identities, recomputes triggers and verifies every one of the 194 reviewed masks against the original. It checks segmentation hit identities against Round 21 separately. Result digests (local)

Run from the project root using its existing local Python environment. The research export writes an unused path as a binary PNG of retained 128-grid alerts and prints component decisions. The example is a fit diagnostic. The tested output (local) exactly matches the 17 cells of Healthy0557-R03.

```powershell
.\Outputs\24_Vetted_Training\Regions\run.ps1 -Task export -Image .\Outputs\02_Sources\JournalData\Rifat\Healthy\HL_557.jpg -Output .\Outputs\24_Vetted_Training\Regions\example.png
.\Outputs\24_Vetted_Training\Regions\run.ps1 -Task compare
```

For a clean refit copy the Python files and launcher to a fresh sibling of Regions and run its launcher with `-Task fit`. The supplied folder refuses to overwrite the lock.
