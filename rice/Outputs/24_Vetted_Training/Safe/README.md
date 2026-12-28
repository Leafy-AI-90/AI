# Prototype guard experiment

**Rejected.** One reserved approved false alert cleared. Six previously detected blast-labelled photos and one photo with possible lesions lost their alerts. Two additional uncertain photos cleared. The baseline remains unchanged.

## Paired evaluation

| Photos | Count | joint_veto alerts | Candidate alerts |
|---|---:|---:|---:|
| Reserved, all triggers approved | 11 | 11 | 10 |
| Reserved, all possible lesions | 5 | 5 | 5 |
| Reserved, mixed or unsure | 10 | 10 | 9 |
| Excluded, all possible lesions | 35 | 35 | 34 |
| Excluded, other | 21 | 21 | 20 |
| Training negatives | 26 | 26 | 15 |
| Previously quiet healthy-labelled | 312 | 0 | 0 |
| Historical blast-labelled screen | 474 | 451 | 445 |
| Archive blast | 17 | 17 | 17 |
| Archive healthy | 11 | 3 | 3 |
| Mask benchmark blast | 30 | 28 | 28 |
| Mask benchmark brown spot | 18 | 1 | 1 |

All 48 benchmark predictions match the original pixel for pixel at 128 and 512. Strict hits remain 80/220 and 73/239. Small hits remain 39/116 and 33/133, including 7/52 and 6/67 tiny hits. See retention (local), summary (local) and changed photos (local).

Source labels indicate photo categories. They do not establish clinical truth. The internal audit samples prior alerts. The historical screen overlaps training and cannot estimate an independent population rate. No weights or cutoffs changed after evaluation.

## Fit and operation

[extract.py](extract.py) verifies all 46 approved trigger masks using the 26 training photos in the split (local). Only these photos have negative targets. The other 176 positive photo proposals come from 161 Round 17 fit photos and 15 old development photos with active filtered alerts. Each positive photo protects all its proposals, including incidental fragments. Three of 179 earlier positive photos lacked active proposals. A [post-lock duplicate check](check_overlap.py) found zero matches across 970 evaluation IDs or registered decoded RGB digests. Capture sessions can still overlap.

The photo representation includes full 512-grid A support, aligned 256-grid context, 128-grid proposal geometry, proximity to light background, blade brightness contrast, colour, and connected interior warm, grey and dark regions. Each class receives half the weight for scale estimation. The fitted arrays (local) contain class indicators, per-feature scales and scaled prototypes. Four blocks contribute equally to squared distance. The second view excludes model responses. In the full view the nearest negative must be closer than 0.75, the nearest positive farther than 0.70 and their distance ratio below 0.80. The visual ratio must be below 0.85. Support, context and interior evidence have additional hard limits in [decision](safe_guard.py). The highest normalized risk must be below one to suppress. This score has no probability interpretation.

Training cleared 11/26 negatives. Leaving each photo group out of the prototype fit cleared 9/26. Both retained 176/176 earlier positive alerts. These diagnostics informed design. They do not measure generalization.

## Reproduction

The lock (local) precedes the paired score (local). With the project Python environment, the callable is `safe_guard.assess(im, a, c, mask128, safe_guard.load())` on an active joint_veto photo. Its inputs are EXIF-oriented PIL RGB, the A and context probabilities, and the filtered 128 mask. The returned reason equals `veto` only when the alert clears. Region scores (local) repeat the photo score for compatibility with the earlier scorer.

Run `.\run.ps1 evaluate` here to replay. [evaluate.py](evaluate.py) directs the shared Training/score.py into this directory. The local score.py is a byte-identical snapshot for the score manifest. To reproduce training, copy the scripts including run.ps1 into an empty sibling folder, run `.\run.ps1 extract`, then `.\run.ps1 train`, then `.\run.ps1 evaluate`. The original training archive and cached earlier models are required. No deployment changes were made.

