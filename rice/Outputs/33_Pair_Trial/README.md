# Joint_veto regional crop trial

Training regions (local) · Matched pairs (local) · Validation (local) · Out-of-fold scores (local) · Locked settings (local) · Full screen (local) · Photos (local) · Changes (local) · Regions (local) · [Native pixel trial](Spatial/README.md)

## Historical screen

The original Joint_veto flagged 108 of 420 Healthy-labelled photographs and 451 of 474 Blast-labelled photographs. These models may remove a whole photo alert only when every trigger falls below its own cutoff for all three seeds. Quiet photos stay quiet. All 1,604 original trigger locations and their scores appear in the region table. A low region score alone has no effect on the final segmentation. No detector or operational settings changed.

| Objective | Epoch | Healthy alerts | Blast alerts | Original 11 audit negatives cleared | Original 70 protected lost | Accepted or unresolved photos lost¹ |
|---|---:|---:|---:|---:|---:|---:|
| Original labels | 8 | 105 | 450 | 1 | 0 | 0 |
| Updated labels | 4 | 106 | 450 | 1 | 0 | 0 |
| Paired ranking | 4 | 108 | 451 | 0 | 0 | 0 |

¹ Counts in the last column use the updated review and cover unique Healthy-labelled photos with at least one accepted or unresolved case. They overlap the preceding column. Before the new review, 38 of 108 flagged photos were unanimous negatives. The updated breakdown is 52 unanimous negatives, 45 with accepted possible lesions, and 11 with unresolved cases only. Nine of the 45 also have unresolved cases. Sixteen of the 26 audit photos now qualify as unanimous negatives. The original 11 are kept as a separate reference.

**None met the retention and reduction criteria together.** The original-label model cleared Healthy0181, Healthy0391 and Healthy0412. The updated-label model cleared Healthy0181 and Healthy0313. Both lost **Rifat0316**, a Blast photo with accepted outlines. The original-label model cleared one nontraining negative, Healthy0412. The updated model cleared a different nontraining negative, Healthy0313. The paired model retained all prior photo decisions. The 312 previously quiet Healthy photos stayed quiet by construction.

The screen is a historical regression check. Previous experiments had already used the audit outcomes. Reported Healthy counts use photo-level source labels, including photos with subsequently accepted outlines. Neither a positive label nor a reviewed mark proves a disease diagnosis. The combined evaluation (local) checks additional controls separately.

## Inputs and split

- Replay (local) rechecked all 164 fit-only source IDs, hashes and fold groups. We used the 128-grid predictions in the prior fit cache as proposals. The reference labels came from the original archive or Round 2 approved masks. A component had to cover at least 8 cells and overlap a reference on at least 5% of its expanded 512-pixel support. This produced 422 positive crops from 159 photos. Five photos had no eligible crop.
- The original negative pool contains 46 approved regions from 26 photos. The [new review](../30_Review_Import/README.md) added 40 positive and 12 negative regions on 44 photos. None of the 26 audit photos, six photos in three suspected overlap groups, or 474 screen Blast photos entered this trial's fit. Seven training photos contain a separately unresolved region. Only adjudicated regions provided targets.
- The original objective has 468 crops across 166 groups. Both updated objectives have 520 crops from 229 photos across 210 groups. Each group receives one deterministic fold. Every group, including matching augmented copies, remains on one side of each split.

## Controlled comparison

`pair_data.py` reads native detector components at 128 and measures the corresponding 512 RGB crop, a six-pixel ring and a wider 22-pixel ring. It extracts color, local contrast, texture, shape and leaf fraction. Three augmented views per training example use joint flips, quarter turns and small translations of image and support before realignment to the detector grid. Evaluation uses the unmodified view.

`fit.py` fits a regularized logistic head to fixed features with Adam. All three objectives start from zero weights and use seeds 117, 281 and 491. Each epoch uses one 256-crop update with equal numbers of each class, weighted inversely by group size. Updated pools allocate half the positive probability to the new review. The paired arm replaces 64 positives per step with examples drawn from the five closest matches across groups by log area and nearby leaf fraction. It combines 60% classification loss with 40% pairwise ranking loss. This tests crop scoring only. It does not train encoder layers.

### Mean five-fold validation AUC

| Objective | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
| Original labels | .9393 | .9483 | .9570 | **.9583** | .9581 |
| Updated labels | .9031 | .9127 | **.9170** | .8932 | .8426 |
| Paired ranking | .8880 | .8964 | **.9055** | .9026 | .8710 |

These pooled out-of-fold AUC values compare checkpoints within an objective. The original and updated validation examples differ. For each objective the highest mean validation AUC fixed a common epoch. Each seed's threshold is 95% of its lowest positive score across fitting and held-out training folds. A zero loss among those validation positives follows from that rule. It cannot establish independent sensitivity. Screening results at the other epochs are diagnostics only.

## Replay

Run from the project root with the original data archive, fit cache and regenerated alert files present. [verify.py](verify.py) independently checks the review masks, training exclusions, digests, per-region to photo decisions, totals and native masks.

```powershell
$env:PYTHONPATH = 'RicePilot/Training/.deps'
.\PostTraining\.venv\Scripts\python.exe -B .\Outputs\33_Pair_Trial\verify.py
```

For a fresh run, use a new sibling directory under Outputs and copy only the Python scripts, preserving the Spatial subdirectory. Run `pair_data.py`, `fit.py`, `score.py`, `Spatial/native.py`, `Spatial/overlap.py`, `Spatial/benchmark.py`, then `verify.py`. Outputs use exclusive creation to preserve this run.
