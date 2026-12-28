# Exploratory photo veto on 970 controls

Summary (local) · All 970 predictions (local) · 26 changes (local) · 76 external controls (local) · 211 external triggers (local) · Checks (local) · [Reproduction](external.py)

Keep an existing Joint_veto alert if **either** the spatial or follow-up model retains it. Suppress only on joint rejection. This rule was examined after the individual results were known. It is exploratory. The procedure used the existing spatial cutoff and the follow-up model (local) column `verified`, with no additional fitting or threshold changes.

| Method | Healthy /420 | Blast /474 | Mask set Blast /30 | Brown spot /18 | Archive Blast /17 | Archive Healthy /11 |
|---|---:|---:|---:|---:|---:|---:|
| Joint_veto | 108 | 451 | 28 | 1 | 17 | 3 |
| Spatial alone | 77 | 447 | 23 | 1 | 17 | 2 |
| Follow-up alone | 72 | 448 | 28 | 1 | 17 | 3 |
| Joint rejection | **82** | **451** | **28** | **1** | **17** | **3** |

Of the 608 original alerts, 582 remained. The 26 suppressed alerts were all on photos with unanimous negative trigger reviews. The combination preserved every originally alerted Blast ID in all three cohorts, both external negative cohorts, and all accepted or unresolved Healthy-labelled photos. The 312 quiet Healthy photos remained quiet by construction. This is a photo-only result. It leaves original trigger masks and segmentations unchanged.

**Training exposure limits interpretation.** Of 52 reviewed negative photos, 36 supplied examples to at least one model. Joint rejection cleared 22 of those 36. All 16 remaining negatives belong to the earlier 26-photo audit. Four cleared on that audit, Healthy0277, Healthy0313, Healthy0527 and Healthy0555. The first, second and fourth were among the 11 original unanimous negatives. Healthy0527 became eligible after the new review. Healthy0393 supplied follow-up training data and counts as exposed. The follow-up also trained on nine accepted Blast photos. These are historical regression results with reused data.

## Checks

- Reopened and hash-checked all 48 benchmark photos and the original 128-grid trigger bank. Used only `before` masks. All 28 archive images and cached maps were checked against their hashes. On archive alerts, the original guard, glare and debris filters restored the 128-grid support.
- Verified each source's decoded RGB digest and the ordered areas of all 211 original external components. The native classifier scored up to 384 systematic samples per component and used its 90th percentile. The photo score is the maximum component score. The 27 quiet external photos have blank scores and zero predictions because they have no active proposal.
- On its own, the spatial rule removed Blast benchmark IDs BLAST2_001, BLAST2_011, BLAST2_019, BLAST2_007 and BLAST2_023, plus archive Healthy photo Z089. None of those suppressions occurred with joint rejection.
- Checked all 970 IDs against the historical split, prior control labels and flags, both models' stored cutoffs, and training membership. The script checks the equivalence between requiring both models to reject and taking the maximum of the two binary predictions. The output files are stored here separately. For a fresh replay, copy `external.py` to a new directory beside this one under Spatial and run it with the project's Python environment using `RicePilot/Training/.deps` on `PYTHONPATH`.
