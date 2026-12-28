# Three-model consensus

**Rejected. Post hoc development only.** The combination was chosen after inspecting individual outcomes. The reserved set therefore provides a descriptive comparison only. No models were refitted, no thresholds changed and no deployment settings changed.

The prior joint_veto alert is cleared on both grids only when all three frozen verifiers explicitly veto it. Training uses local colour with threshold 0.25. Global uses whole-photo evidence at 0.02. Deep uses pooled frozen SegFormer features at 0.0855357309947039. Each verifier keeps all its existing guards. Image IDs and review decisions are used only to pair and audit results.

## Paired results

| Photo subset | Photos | Prior alerts | Consensus alerts |
|---|---:|---:|---:|
| Historical Healthy label | 420 | 108 | 102 |
| Reserved unanimous No lesion | 11 | 11 | 9 |
| Fit unanimous No lesion | 26 | 26 | 24 |
| Excluded unanimous No lesion | 1 | 1 | 1 |
| Possible lesion | 40 | 40 | 38 |
| Mixed | 26 | 26 | 26 |
| Hold | 4 | 4 | 4 |
| Screen Blast | 474 | 451 | 451 |
| Benchmark Blast | 30 | 28 | 28 |
| Benchmark Brownspot | 18 | 1 | 1 |
| Archive Blast | 17 | 17 | 17 |
| Archive Healthy | 11 | 3 | 3 |

The six rows after Historical Healthy partition its 108 previous alerts. All 312 quiet photos remained quiet. Only four of the six removed alerts were approved false positives. **Two protected alerts were lost, leaving 68 of 70.** Both had been excluded from fitting. These losses violate the retention criterion even though all prior screen Blast alerts survived.

| Cleared region | Review subset | Category | Area on 128 grid |
|---|---|---|---:|
| Healthy0313-R01 | Reserved No lesion | Tip | 61 |
| Healthy0555-R01 | Reserved No lesion | Edge | 13 |
| Healthy0098-R01 | Fit No lesion | Occlusion | 27 |
| Healthy0239-R01 | Fit No lesion | Tip | 13 |
| Healthy0122-R01 | Protected possible lesion | Tip | 10 |
| Healthy0367-R01 | Protected possible lesion | Edge | 17 |

Recomputed benchmark matches were unchanged at 80 of 220 lesions on the 128 grid, including 39 small and 7 tiny matches. At 512 the counts stayed at 73 of 239 lesions, including 33 small and 6 tiny. No prior matches were lost or new matches gained in either grid.

## Verification and reproduction

The comparison verified the three locked model and scoring manifests, aligned 970 paired photos and 194 reviewed regions, and recomputed benchmark metrics. Live testing reloaded the original images for all six changes plus a two-vote disagreement. All six changes yielded empty 128 and 512 masks. Healthy0196 retained 49 and 1,085 pixels respectively. Every live vote matched its frozen report and numeric photo scores agreed within 0.0001.

From this directory, PowerShell commands use the project's local environment.

- `./run.ps1 -Action live` repeats raw-image inference, writes PNGs to Live and records hashes, votes and scores in live.csv.
- `./run.ps1 -Action score` checks the frozen reports and live results, produces photos.csv, regions.csv, summary.csv, cleared_regions.csv and retention.csv, and records artifact hashes in scored.json.
- `./run.ps1 -Action predict -Photo input.jpg -Mask output.png -Grid 128` predicts an individual image using the research control. The output path must be unused. Both 128 and 512 grids are supported.

