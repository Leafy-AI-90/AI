# Leafy AI | False alarms and the training limit

**Decision.** Keep the operational model unchanged. There is no demonstrated ceiling for SegFormer B0. There is a specific limit to the current alert rules, and longer training on the old objective has already cost sensitivity. The next experiment should teach the model which similar-looking marks to distinguish, then test whether more epochs help under the same protection rules.

This audit re-counts saved predictions and human decisions. It does not rerun the network or alter the data. [Recount script](recount.py) · Recomputed counts (local)

## What the numbers mean

| Method | Healthy-labelled photos flagged | Blast-labelled photos flagged | Small matches at 512 | Tiny matches at 512 |
|---|---:|---:|---:|---:|
| A_filtered, operational | 114/420 (27.14%) | 451/474 (95.15%) | 23/133 | 2/67 |
| Combined | 111/420 (26.43%) | 451/474 (95.15%) | 26/133 | 2/67 |
| Joint_veto, research reference | 108/420 (25.71%) | 451/474 (95.15%) | 33/133 | 6/67 |

[Full-resolution decoding and mask comparisons](../17_Multiscale/README.md) · Photo identities (local) · [Operational choice](../17_Multiscale/selected.json)

The research reference keeps the same 451 blast IDs as A_filtered and flags six fewer healthy-labelled photos. The two photo columns use a different set from the mask columns. Tiny lesions are a subset of small ones. The source [Rifat dataset](https://data.mendeley.com/datasets/vwv3nry3wr/1) gives photo classes. A photo alert may point at the wrong location. Joint_veto also inherits two lost larger matches relative to Combined and increased fragmentation.

**25.71% is the false-positive rate against the supplied labels.** The true false-positive rate on disease-free leaves is unknown. Among 108 flagged photos, 38 had every alert marked No lesion. The remaining 70 had at least one possible or uncertain mark, including 26 mixed photos. Among 194 regions, 102 were marked No lesion, 84 Possible and 8 Unsure. A possible mark does not confirm blast. Dividing 38 by 420 would mix two different standards of evidence. The other 312 photos were quiet and did not undergo this trigger review.

Human decisions (local) · Photo totals (local) · [Data split](../24_Vetted_Training/Split/README.md)

## Why false alarms persist

- **Lookalikes.** Two reviewers independently tagged 65 marks as leaf edges. Of those, 46 were marked No lesion, 16 Possible and 3 Unsure by the user. That accounts for 45% of the 102 rejected marks. Of 20 photos with only jointly tagged edge alerts, just 10 had all alerts rejected. Edge position is useful context. Suppressing every edge would erase protected marks.
- **Limited negative supervision.** The last verifier used 46 regions on 26 photos. Of the 38 all-negative photos, 11 went to the audit and one overlapped a mixed group. Treating every pixel on all 108 photos as negative would train against potentially real lesions.
- **Limited evidence for tiny targets.** The 67 tiny references at 512 come from five photos, 55 on PS77 and PS78 alone. Only 10 had any overlap with a final predicted component and six met the one-to-one intersection-over-union threshold of 0.50. Boundary refinement alone has little to work with on the remaining 57. Target-level evidence (local)
- **Separate photo and mask logic.** A photo alert requires an eight-cell connected component on the 128 grid. A correct isolated four-cell prediction cannot trigger it alone. At 512 the photo-trigger mask touched only one of the 67 tiny targets and strictly matched zero, even though final segmentation matched six. A veto can only remove existing alerts. [Alert protocol](../17_Multiscale/Benchmark/protocol.md) · [Trigger checks](../24_Vetted_Training/Regions/README.md)

## New diagnostic using saved alerts

For each currently flagged photo, keep its largest accepted component on the 128 grid. Count the photos that would go quiet at each stricter minimum. These are retrospective counts from saved regions (local), before the later region filter. No probabilities were recomputed.

| Minimum cells | All alerts marked No lesion cleared | Possible, mixed or unsure photos lost | Blast alerts lost | Healthy-labelled alerts left |
|---:|---:|---:|---:|---:|
| 8 | 0 | 0 | 0 | 108 |
| 9 | 1 | 2 | 0 | 105 |
| 10 | 3 | 5 | 4 | 100 |
| 12 | 5 | 9 | 9 | 94 |
| 16 | 14 | 22 | 26 | 72 |

Even the first increase drops two protected photos. Every larger minimum removes those same photos. This rules out a stricter universal size cutoff under the current protection requirement on this sample.

## What additional training already did

1. In [hard-negative training](../13_Hard_Negatives/README.md), the earlier reduced-JPEG control flagged 115 healthy and 452 blast photos. At epoch one the trained network flagged 96 and 445. At epoch eight it flagged 83 and 435. The lower false-alarm count cost 17 previously detected blast photos. Compare these numbers only within that experiment.
2. The [encoder experiment](../14_Encoder/README.md) did fine-tune the encoder. Its protected output left all photo decisions unchanged. In a separate [12-epoch experiment](../17_Multiscale/Training/README.md) only the correction layer was trained. Training loss (local) fell from 0.778 to 0.691, while development tiny hits stayed at 0/11 every epoch. This cannot establish a ceiling for the encoder.
3. [Tiled inference](../21_Joint_Challenge/Supplement/README.md) recovered two tiny matches on one photo and added two unmatched marks. All 108 alerts remained. [Eight subsequent filters](../24_Vetted_Training/README.md) cleared zero to three of 11 reserved false alarms and each lost two to nine blast alerts. The [107-alert result](../24_Vetted_Training/Global_calibrated/README.md) was calibrated after seeing the evaluation outcomes. It is exploratory.

## Proposed controlled experiment using the existing photos

1. **Restore reproducibility.** Recreate missing intermediate files in an isolated location after disk work. Verify hashes where available, then reproduce the native RGB baseline and exact IDs. Check disk capacity before regenerating caches. Do not trust an old verification marker by itself.
2. **Complete the labels.** Import and validate the editable review (local) for 92 ambiguous regions and 15 blast photos dropped by one or more filters. Use approved contours for positives, explicit rejected regions for negatives and an ignore mask for unknown pixels. Audit the 23 unflagged blast-labelled photos separately. These differ from the 15 regression cases. Preserve a test partition before using any of these labels for training.
3. **Isolate the training changes.** Use the same starting weights, sampling budget, seeds and validation schedule. Compare continued training with the old objective, updated labels and balanced paired crops with the encoder frozen, then the same crops with only the last encoder stages unfrozen at a lower learning rate. Pair edge defects with similarly sized approved lesions. Keep a wider leaf view alongside native detail. Sample by photo and lesion so dense photos cannot dominate. Apply random flips, rotations and translations to photos and masks together inside training folds only.
4. **Test the alert rule separately.** Compare the old gate with a high-resolution candidate path that can propose a small region before the eight-cell cutoff. Require wider context to verify it. Test leaf location as a feature. Preserve the original controls and record location-level losses even if a photo remains flagged.
5. **Measure the benefit of training time.** Compare checkpoints at epochs 1, 2, 4, 8 and 16 over three seeds. Choose thresholds and checkpoints only on inner development folds. Group by source photo, leaf where known, near duplicates and all augmented copies. Check overlap with earlier training before treating any group as unseen. Report out-of-fold results and per-photo paired changes. Use leave-one-photo-out sensitivity checks on the five tiny-bearing photos where prior exposure permits. Keep any sealed holdout untouched until the complete procedure is fixed.
6. **Decision rule.** On the historical regression screen, require fewer than 108 healthy-labelled alerts, retain all 451 blast IDs, protect unresolved marks and report new alerts on the 312 quiet photos. Track every small and tiny match at 128 and 512, false regions per photo, splits and larger losses. Require a reduction in reviewed false alarms on held-out groups at matched sensitivity before promotion. Gains confined to training, to one seed, or to PS78 alone are insufficient. If later epochs repeatedly lose protected hits or fail to improve held-out false alarms, stop extending that training schedule.

The screen and former audit have influenced model choices. They measure regression on the current samples. Validation on reused photos cannot establish an independent field rate. [Cawley and Talbot on model-selection bias](https://www.jmlr.org/papers/v11/cawley10a.html)

### Why test local detail with broader context

[Xie and colleagues, Phytopathology](https://pubmed.ncbi.nlm.nih.gov/38968142/) tested global context and feature fusion for small rice-blast objects. [Hoyer and colleagues, ECCV](https://arxiv.org/abs/2204.13132) combined high-resolution crops with wider lower-resolution views in segmentation. The first study evaluated object detection and the second used other scenes. Neither estimates the improvement achievable on this dataset.

## Independent read-only integrity audit

All 122 model weight files found and 359 scoring and lock references across rounds 17, 21 and 24 matched local records. The 107 draft cases, 111 alert masks, 85 distinct photos and v2 editor ZIP passed integrity checks. The missing older v1 ZIP was reproducible in memory.

Missing intermediates include 48 hash-indexed probability maps across rounds 12–17, 507 round 17 training cache entries and 28 round 20 held-out predictions. [Round 17 replay](../17_Multiscale/Benchmark/map17.py) tries to open absent maps when the old verification marker exists. Affected runs cannot replay as written. Standalone inference can compute maps from weights, but it was not tested in this audit.

All 1,173 files in the available Git snapshot matched after allowing for line endings. Most Outputs files are outside that snapshot. Local checksums show consistency with local records. No evidence of deliberate tampering was found. The audit cannot identify who removed files, establish intent or independently authenticate the local manifests.

