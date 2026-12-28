# Native pixel support trial

Input pixels (local) · Grouped scores (local) · Frozen model settings (local) · Overlap totals (local) · Per-photo overlap (local) · Refined masks (local) · Historical alert test (local) · Region scores (local) · All photos (local)

## Localization

This branch measures the area of the original 128-grid alert after projection onto the EXIF-oriented photo, then keeps only pixels scoring above a fixed threshold. This filter can shrink existing alerts. It cannot recover an accepted outline outside the original trigger. The 123 binary PNGs use white for retained trigger pixels. They are separate experimental predictions. The [sparse review labels](../../30_Review_Import/README.md) use a different convention.

| Photo subset | N | Accepted pixels covered before | Accepted pixels kept | Rejected pixels covered before | Rejected pixels removed |
|---|---:|---:|---:|---:|---:|
| Training | 70 | 78,600 | 78,600 | 288,590 | 164,043 |
| Earlier audit | 26 | 7,956 | 7,956 | 228,990 | 88,129 |
| Blast regression review | 15 | 3,390 | 3,359 | 0 | 0 |
| Remaining nontraining photos | 12 | 12,108 | 12,079 | 10,243 | 1,881 |

The audit lost no previously covered positive pixel. It shed 38.5% of known negative area. In other nontraining photos the filter lost 60 accepted pixels across Healthy0566 (29), Rifat0166 (2), Rifat0218 (21) and Rifat0419 (8). No photo lost its entire positive overlap. Pixel totals are area-weighted and can be dominated by a single large trigger. The audit was used in earlier experiments.

Unknown pixels are excluded from these quality counts. On the 85 new review photos the comparison uses only the imported masks, even if an older rejected trigger is present nearby. On 38 other photos with unanimous prior No lesion judgments it uses those explicit trigger negatives. Prior accepted area provides a local reference only. The known supervision is sparse. These results measure neither full-image IoU nor final 512-grid segmentation quality.

## Photo retention

**The spatial veto failed the blast retention criterion.** It reduced Healthy-labelled alerts from 108 to 77 and Blast alerts from 451 to 447 on the 894-photo screen. It lost Rifat0047, Rifat0166, Rifat0357 and Rifat0696. It also removed unresolved Healthy0269. Every Healthy photo with an accepted positive stayed flagged. The 312 previously quiet Healthy photos stayed quiet by construction.

Of 30 cleared photos with only explicit negative decisions, 22 supplied training pixels. Eight were outside training, including 7 of 16 negatives on the updated audit. Five of those seven belonged to the 11 original audit negatives. This comparison uses only the existing historical screen. The earlier audit influenced previous method development.

The whole-photo test is distinct from the localization test. It uses up to 384 systematically spaced original pixels per alert and takes the 90th percentile of their scores. Only if **every** trigger falls below 0.294724 does the photo become quiet. The retention cutoff is 90% of the weakest positive region score over fitting and group-held-out scoring. It was fixed before historical screen scoring. No metadata or review labels enter inference.

## Fit and validation

The model uses 26,450 native training pixels, including 12,677 positive and 13,773 negative. Each image supplies up to 384 points per supervised class. The positive pixels come from accepted outlines. The negatives come from approved local rejections in the new review and 46 approved prior triggers on 26 other photos. Unlabeled pixels never enter the training targets. All 26 earlier audit photos, six photos from suspected overlapping groups and all screen Blast photos are outside training.

The 70 photo groups are partitioned into five deterministic folds. The model uses 96 Extremely Randomized Trees with balanced classes, minimum leaf size 12 and seed 117. Inputs include the ordered color differences at each pixel and statistics over its eight neighbors sampled at one native pixel and three broader scales. The pixel cutoff of 0.062159 is the first percentile of positive out-of-fold scores. The calibration scores retained approximately 99.0% of sampled positive pixels by construction. Only one spatial seed was evaluated.

The [parent trial](../README.md) includes replay instructions. `native.py` trains and freezes the model, `overlap.py` measures all reviewed trigger pixels and `benchmark.py` measures whole-photo changes against Joint_veto. None of these scripts changes operational predictions.
