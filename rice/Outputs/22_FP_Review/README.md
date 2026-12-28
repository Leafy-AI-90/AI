# Rice blast | False alarm audit

Review 194 regions (local) · Region records (local) · Photo summaries (local) · [Benchmark](../21_Joint_Challenge/README.md)

The `joint_veto` research model alerted on **108 of 420 photos labelled Healthy (25.7%)**. All 108 appear here. The benchmark counts these as false alarms against whole-photo labels. **Symptoms remain unconfirmed.** The outlines show what triggered the model. Neither the source labels nor the two AI reviews establish disease or verify lesion boundaries.

**In 20 of 108 photos, both reviews independently classified every trigger as an edge.** Even among those 20, four need a source label check and one remains uncertain. In Healthy0413-R01 (local), a brown wedge touches the leaf margin. Removing every edge alert could hide such marks.

## What the two reviews saw

The reviews agreed on the category for **165 of 194 regions (85.1%)**. The remaining **29 disagreements span 23 photos**. Agreement measures consistency of description. All decisions start pending.

| Region category | First | Second | Both agreed |
|---|---:|---:|---:|
| Edge | 73 | 69 | 65 |
| Streak | 40 | 39 | 36 |
| Spot | 37 | 35 | 31 |
| Discoloration | 14 | 13 | 9 |
| Occlusion | 7 | 12 | 7 |
| Tip | 6 | 6 | 5 |
| Background | 6 | 7 | 5 |
| Unclear | 6 | 4 | 3 |
| Damage | 5 | 9 | 4 |
| **Total** | **194** | **194** | **165** |

| Photo composition | First | Second | Both agreed |
|---|---:|---:|---:|
| Every region classified as edge | 23 | 21 | 20 |
| Edge plus another category | 24 | 23 | 21 |
| No edge regions | 61 | 64 | 61 |

The last column counts photos in the same group on both passes. Six changed groups. **49 photos have multiple regions**, with up to five in one photo. The other 59 have one each. The primary category in `photos.csv` describes the largest one. Healthy0563 (local) has a red streak (local), a disputed mark (local) and a separate edge trigger (local).

## Review order

| Flag in priority order | First pass regions | Second pass regions | Combined regions | Combined photos |
|---|---:|---:|---:|---:|
| Check source label | 78 | 78 | 85 | 63 |
| Uncertain | 42 | 31 | 37 | 20 |
| Routine | 74 | 85 | 72 | 25 |
| **Total** | **194** | **194** | **194** | **108** |

Each region takes the higher priority of its two flags. Each photo takes the highest priority across its regions. A label check means a visible mark warrants inspection. The **Disagreement** filter covers category differences across all priority levels.

- Healthy0043-R01 (local) shows a blurred brown mark. The reviews split between spot and discoloration.
- Healthy0384-R01 (local) shows a pale loop near a vein. Both reviews left its nature unclear.

## Vet each alert

**Decide whether the model raised a false alarm in the outlined area.** The pink outline locates the alert. You do not need to grade its shape, confirm the AI category or diagnose disease.

1. Open Review.html (local) locally with the Outputs folders in place. Inspect one region at a time. Zoom or drag the close-up. Use **Hide outline** to see the underlying detail and **Show outline** to check the location.
2. Choose **No lesion** for a false alarm, **Possible lesion** for a suspicious mark or **Unsure** if you cannot tell. Each answer advances to the next unanswered region within the current filters.
3. **Undo** reopens the last changed region and restores its previous answer. **Back** and **Next** browse without answering. Open **Region details** to read both AI opinions, add notes or edit the category.
4. Use **Export JSON** before leaving. Browser storage can fail for local files. `Leafy_FP_c8640083b1.json` includes all 194 regions. To restore a backup, open **Find & settings**, select **Import JSON** and confirm replacement of your local answers, categories and notes.

**Keep this evaluation screen separate from training.** You must vet the regions before any training work. The export records review decisions only and sets `training_authorized` to `false`. No model weights, source labels or benchmark scores changed.

## Evidence and checks

The Round 21 screen (local) identifies the 108 Healthy alerts from [Rifat et al., Mendeley Data v1](https://data.mendeley.com/datasets/vwv3nry3wr/1) ([source notes](../02_Sources/JournalData/REPORT.md), originals (local)). Each trigger contains at least eight pixels connected by sides or corners on the filtered 128 × 128 grid before spatial and tiled edits. An [independent replay](Audit/replay.py) matched all 108 masks with zero differing pixels (local) across 5,239 trigger pixels. This checks extraction only.

- [Near-duplicate screening](Audit/duplicates.md) · First review (local) · Second review (local)
- [Trigger method](Core/README.md) · Manifest (local) · Photo masks (local) · Region masks (local) · Individual sheets (local) · Nine contact sheets (local)
- Replay counts (local) · Replay masks (local) · [Extractor](Core/extract22.py) · [Mask verification](Core/masks22.py)
- [Review builder](build_review.py) · [Page template](review_template.html) · [Data checks](verify_review.py) · [Review tests](test_review.cjs)
