# Multileaf experiment

**Keep the existing selection.** Adding 15 multi-leaf photos cleared one further healthy alert (Healthy0154 (local)) and also removed one more blast alert (Rifat0109 (local)) relative to the matched control. Compared with joint_veto, the multileaf model reduced healthy alerts from 108 to 96 of 420 (−2.86 percentage points) and blast alerts from 451 to 439 of 474 (−2.53 points). Both verifiers lost sensitivity. The [existing default](../17_Multiscale/selected.json) remains A filtered. Joint veto is a separate research comparison. Neither new verifier was promoted.

**The apparent retention on the archive and masks is weak evidence.** None of the 17 held blast images, 30 masked blast images or 15 development blast images passed the fixed checks required to let the learned verifier act. Only one held healthy photo, Z089 (local), reached it. Both arms cleared that photo. No extra held decision changed from the added training photos. On the Rifat screen, 35 of 451 previously flagged blast images reached the verifier and 12 were incorrectly suppressed by the multileaf model. Of 108 previously flagged healthy images, 29 reached it and 12 were cleared.

Alert chart (local) · Changed predictions and all 28 held photos (local) · Training photos and held healthy photos (local) · Held blast photos (local)

## Separate routing diagnostic

The scene rule selected 28 of 970 photos, but none passed all the checks needed for the learned verifier to run. Both routed arms exactly reproduced joint_veto. Routing lost the improvement on Z089 (local). Keep the existing default. [Routed comparison and coverage](Benchmark/Routing/README.md)

## Matched results

| Method | Held healthy / 11 ↓ | Held blast / 17 ↑ | Screen healthy / 420 ↓ | Screen blast / 474 ↑ | Small 128 / 116 | Small 512 / 133 |
|---|---:|---:|---:|---:|---:|---:|
| A filtered | 3 | 17 | 114 | 451 | 27 | 23 |
| Combined | 3 | 17 | 111 | 451 | 34 | 26 |
| Joint veto | 3 | 17 | 108 | 451 | 39 | 33 |
| Control | 2 | 17 | 97 | 440 | 39 | 33 |
| Multileaf | 2 | 17 | 96 | 439 | 39 | 33 |

Healthy columns count alerts on healthy-labelled photos. Blast columns count positives on blast-labelled photos. A positive means at least eight connected pixels on the 128 grid. These labels do not say whether a particular region is a lesion. The two small columns count matched annotated regions in a separate set of 48 mask pairs.

Joint veto flagged 2 of 7 healthy groups and 6 of 6 blast groups. Control flagged 1 of 7 healthy groups and 6 of 6 blast groups. Multileaf flagged 1 of 7 healthy groups and 6 of 6 blast groups. A group is counted once if any photo triggered an alert. These are visual groups based on nearby frames and appearance. The archive does not establish independent farms or capture sessions.

## Reading the changed cases

The added training data altered decisions on just two Rifat images. Healthy0154 has two dark streaks near the lower blade margin. Rifat0109 shows a brown streak near the center. Their multileaf scores were 0.24395 and 0.24342, both just below the 0.25 cutoff. The source labels differ, and neither photo has a confirmed lesion outline for this test. Interpretation is limited by label quality. In held image Z089, the raw overlay includes bright gaps between leaves. The overlays show raw model signals, without establishing their cause.

## Changes by photo ID

| Comparison | Image labels | Removed | Removed IDs | Added IDs |
|---|---|---:|---|---|
| Control vs Joint veto | archive Healthy | 1 | Z089 | none |
| Control vs Joint veto | screen Healthy | 11 | Healthy0098, Healthy0181, Healthy0205, Healthy0216, Healthy0313, Healthy0338, Healthy0391, Healthy0526, Healthy0527, Healthy0528, Healthy0555 | none |
| Control vs Joint veto | screen Blast | 11 | Rifat0050, Rifat0166, Rifat0218, Rifat0300, Rifat0316, Rifat0366, Rifat0402, Rifat0419, Rifat0613, Rifat0665, Rifat0696 | none |
| Multileaf vs Joint veto | archive Healthy | 1 | Z089 | none |
| Multileaf vs Joint veto | screen Healthy | 12 | Healthy0098, Healthy0154, Healthy0181, Healthy0205, Healthy0216, Healthy0313, Healthy0338, Healthy0391, Healthy0526, Healthy0527, Healthy0528, Healthy0555 | none |
| Multileaf vs Joint veto | screen Blast | 12 | Rifat0050, Rifat0109, Rifat0166, Rifat0218, Rifat0300, Rifat0316, Rifat0366, Rifat0402, Rifat0419, Rifat0613, Rifat0665, Rifat0696 | none |
| Multileaf vs Control | screen Healthy | 1 | Healthy0154 | none |
| Multileaf vs Control | screen Blast | 1 | Rifat0109 | none |

All paired comparisons (local) · All photo scores and protection rules (local) · Changes from any prior method (local)

## Lesion checks

The control and multileaf branches preserved every pixel in all 96 joint masks, so no matched lesion IDs or true-positive pixels changed.

| Model | Grid | Matched | Tiny | TP pixels | IoU | Boundary F1 | Unmatched | Single pixels | Splits | Merges |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A filtered | 128 | 67/220 | 2/52 | 9337 | 30.79% | 52.31% | 117 | 0 | 19 | 6 |
| Combined | 128 | 75/220 | 3/52 | 9441 | 31.05% | 53.03% | 107 | 0 | 17 | 7 |
| Joint veto | 128 | 80/220 | 7/52 | 9408 | 30.96% | 53.00% | 121 | 3 | 19 | 6 |
| Control | 128 | 80/220 | 7/52 | 9408 | 30.96% | 53.00% | 121 | 3 | 19 | 6 |
| Multileaf | 128 | 80/220 | 7/52 | 9408 | 30.96% | 53.00% | 121 | 3 | 19 | 6 |
| A filtered | 512 | 63/239 | 2/67 | 155095 | 31.62% | 45.71% | 136 | 0 | 17 | 8 |
| Combined | 512 | 68/239 | 2/67 | 158703 | 32.24% | 47.02% | 127 | 0 | 16 | 10 |
| Joint veto | 512 | 73/239 | 6/67 | 157576 | 32.07% | 46.96% | 142 | 0 | 19 | 8 |
| Control | 512 | 73/239 | 6/67 | 157576 | 32.07% | 46.96% | 142 | 0 | 19 | 8 |
| Multileaf | 512 | 73/239 | 6/67 | 157576 | 32.07% | 46.96% | 142 | 0 | 19 | 8 |

Per-scale metrics (local) · Paired matches by size (local) · Changed lesion IDs (local) · True-positive losses (local) · All target-level rows (local)

The 48 unchanged reference pairs are evaluated at 128 and 512 using the [existing component and boundary evaluator](../15_Boundaries/Benchmark/evaluate15.py). Counts differ across grids because the same labels are rasterized separately. The verifier can only clear an entire prior alert. It cannot add a missed lesion, improve its outline or split touching leaves. The Zenodo photographs carry no supplied leaf outlines, lesion masks or individually recorded vetting decisions.

## What changed in training

The existing SegFormer and its segmentation heads stayed frozen. A separate 11,273-parameter convolutional network scored small and wider views around candidate spots. Each training arm saw the same 439 base photographs and 15 extra slots per epoch. The control repeated 15 older healthy examples per epoch, sampling 141 distinct old photos over the full run, while the treatment filled those slots with 15 additional healthy-labelled Zenodo photographs. Each arm ran 16 passes, 240 optimization steps and 7,264 photo slots. The 7,024 base slots match exactly across arms, including sampling and transform seeds. Both selected the final epoch on the same 68 development photos. The control and multileaf development losses were 0.3031 and 0.3111. The control16 and multi16 rows in the CSV files are final-epoch reproducibility checks, identical to the respective selected-model scores.

The verifier examines only positive joint_veto alerts. Large responses, warm-colored regions, strong support from the 256 model and unsuitable component counts bypass the veto. All remaining local scores must be below the frozen 0.25 cutoff to clear a frame. [Training protocol](Training/protocol.md) · Weights and epoch selection (local) · Common training pool (local) · New training inputs (local) · Paired exposure check (local)

## Scope and separation

[Zenodo 21140529](https://doi.org/10.5281/zenodo.21140529) supplied the 15 training photos in 12 visual groups and 28 held checks. Exact SHA-256 checks found no overlap with the 402 rejected gallery images, the 13 pending single-leaf candidates, or the 1,449 prior fit, development, mask and Rifat screen records. All 26 healthy archive photos had been placed in the separate Round 18 view-only area. This experiment did not reinstate either review queue. Earlier project photos have visual counterparts in the same archive. The exposure ledger (local) was checked for matching archive members, with no hits in these 43 rows.

The frozen split (local) uses visual grouping and duplicate checks. The archive is small and the framing of healthy scenes differs from many blast images. Neither repeated Rifat testing nor same-archive checks establish field generalization. A result on 17 blast photos cannot establish zero sensitivity loss.

[Data and exclusions](Data/README.md) · [Training and inference](Training/README.md) · [Independent audit](Audit/README.md)

[Benchmark protocol](Benchmark/protocol.md) · Data checks (local) · Replay record (local) · All aggregate counts (local) · [Benchmark runner](Benchmark/run.ps1)

Replay used original RGB at full JPEG resolution with EXIF orientation, hash-checked model maps and the existing joint-veto rule. The 942-image control replay took 162.2 s. Held inference took 9.6 s. Scoring took 131.0 s. The former default selection file remains unchanged.
