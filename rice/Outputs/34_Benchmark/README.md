# Leafy AI | Joint_veto comparison after the 107 reviews

**Decision.** Keep Joint_veto as the research reference. The operational default remains A_filtered. The new model improved the score on the current photographs, but its false-alarm reduction did not repeat consistently when the scored groups were removed from training. No automatic replacement was made.

Cleared photos with region links (local) · 894 decisions (local) · Grouped checks (local) · 26 unresolved review cases (local) · [Research predictor](../32_Review_Trial/README.md)

## Main result

| Method | Healthy-labelled alerts /420 | Alert rate | Blast-labelled alerts /474 | Prior blast IDs lost |
|---|---:|---:|---:|---:|
| Joint_veto | 108 | 25.71% | 451 | 0 |
| Preplanned combined filter | 108 | 25.71% | 451 | 0 |
| Updated region classifier | 106 | 25.24% | 450 | 1 |
| Whole-photo verifier with approved blast reviews | 72 | 17.14% | 448 | 3 |
| Native pixel verifier | 77 | 18.33% | 447 | 4 |
| **Both verifiers must reject, exploratory** | **82** | **19.52%** | **451** | **0** |

The last rule removed 36 alerts on 26 photos where every marked region was rejected. It kept the original 451 blast IDs (95.15% sensitivity against supplied photo labels), all 45 healthy-labelled photos with accepted outlines, and all 11 further photos with unresolved marks. The 312 previously quiet photos cannot acquire alerts in a veto-only model. The 23 previously missed blast photos also remain missed.

The supplied healthy class is a photo label. The rate is measured against that label. It is not a verified disease-free field error rate. The apparent drop is 6.19 percentage points or 24.1% fewer flagged photos. Of the 26 removals, **22 supplied training data** and four were outside both verifier fits. The four were Healthy0277, Healthy0313, Healthy0527 and Healthy0555. The 26-photo internal audit contained 16 entirely rejected photos after this review. Four cleared. Three belonged to the original 11 unanimous negatives. The audit was already used in past comparisons.

[970-photo independent recount](../33_Pair_Trial/Spatial/External/README.md) · [Original plan](../32_Review_Trial/protocol.md) · Fixed tests (local) · Follow-up (local)

### What survived retraining

The fitted model was selected after inspecting component errors. Three subsequent evaluation runs each rebuilt the two verifiers in five outer folds. The scored photo group was excluded from fitting and threshold calibration. Existing SegFormer predictions stayed frozen. Grouping used known overlapping healthy views and blocks of 12 consecutive blast IDs as a proxy for related photos. These runs reuse one collection and do not establish field performance.

| Group partition | Healthy alerts | Blast alerts | Reviewed false alarms cleared | Other loss |
|---|---:|---:|---:|---|
| 1 | 103 | 451 | 4 | Healthy0122, unsure |
| 2 | 106 | 450 | 2 | Rifat0166, blast |
| 3 | 108 | 451 | 0 | None |

No rejected photo was cleared in every partition. The apparent 82/420 score depends heavily on training examples. Even among the four non-fit improvements, only Healthy0527 was cleared in two partitions. No partition satisfied both the reduction requirement and every protection rule. Photo-level audit (local)

## What was trained

| Priority | Work completed | Finding |
|---|---|---|
| 1. Review import | 107 cases covering 85 photos. Full export checked against the original dataset. | 63 accepted cases with 80 contours and 18 explicit negatives were eligible across 68 photos. 26 cases were excluded. |
| 2. Matched examples | Compared the old negative pool, updated labels and a ranking loss pairing five similar examples per negative. | The paired model tied Joint_veto. The updated model alone lost Rifat0316. |
| 3. Leaf boundaries | Measured background distance, edge continuity, colour and context. Trained the separate native-resolution classifier on 26,450 labelled pixels from 70 photos. | Pixel-level trimming removed 38.5% of rejected audit pixels, but lost 60 previously covered approved pixels elsewhere. The candidate uses the classifier only to check whole-photo alerts. |
| 4. Detail and context | Paired native 64-pixel crops with 256-pixel surroundings and tested a third whole-frame view. | The paired view won development. The whole-frame view did not consistently help. |
| 5. Independent proposals | Compared eight and 64 candidate locations per photo outside the old eight-cell rule. | Sparse proposals reached 9 of 67 tiny targets. Dense proposals reached 20. Verification prevented new strict tiny hits. |
| 6. Encoder | Compared frozen SegFormer B0 features with trainable stage four. Earlier stages stayed frozen. | Mean paired development crop Dice at epoch 16 rose from 0.267 to 0.387. The primary strict mask score did not improve. |
| 7. Longer training | Four encoder configurations, three seeds each, 16 epochs. Logged epochs 1, 2, 4, 8 and 16. | Paired fine-tuning improved late in training. The selected additive detector raised blast alerts to 452 and healthy alerts to 110, including Healthy0008 and Healthy0147. |

The encoder branch used the earlier 439 training and 68 development photos. The new reviews trained the suppression models separately. The final whole-photo verifier used 161 earlier positive fit photos, 67 eligible healthy-labelled photos and nine approved blast photos. One approved photo had a contour away from its old trigger and contributed only a photo-level target. The pixel verifier used explicit labelled locations. Together the verifiers used 74 healthy-labelled and nine blast-labelled screen photos. Counts overlap across tasks.

[Review import and sparse masks](../30_Review_Import/README.md) · [Pixel experiment](../33_Pair_Trial/Spatial/README.md) · [Paired experiments](../33_Pair_Trial/README.md) · [Encoder, coverage and training](../31_Encoder_Trial/README.md) · Epoch history (local)

### How annotations were handled

The downloaded JSON was complete. The pasted fragment ended during the second case. Of 64 accepts, Healthy0275-R02 also asked for a correction and was set aside. The 15 change requests and 10 unsure cases were also set aside. These 26 exceptions are separate from the 26 false-alarm photos cleared by the candidate. Healthy0436-R02 contributed only its explicitly rejected area. Unknown pixels remained unlabelled. An accepted visible mark is not confirmation of blast.

## Lesion accuracy

The unchanged strict evaluation pairs connected components one-to-one at intersection over union of at least 0.50 on 30 blast photos. Eighteen brown-spot photos are controls. This is a separate set from the 894-photo screen.

| 512-grid method | Small /133 | Tiny /67 | Unmatched regions | Split lesions |
|---|---:|---:|---:|---:|
| Joint_veto | 33 | 6 | 142 | 19 |
| Experimental dual veto alone | 33 | 6 | 142 | 19 |
| Verified dense overlay on positive photos | 36 | 6 | 146 | 19 |
| Dense addition without the verification gate | 39 | 9 | 282 | 21 |

The two-verifier rule kept every previous alert in the mask and archive controls. Its retained masks are unchanged by construction. The separate dense overlay preserved all earlier mask pixels and hits but gained only PS79 regions 8, 13 and 15. At 128, small matches rose from 39 to 42 of 116 and tiny stayed at 7 of 52. The dense overlay remains separate. The 512-grid tiny references come from five photos, with 55 of 67 on PS77 and PS78 alone.

[Strict counts](../31_Encoder_Trial/benchmark.csv) · Dense experiment (local) · [Overlay results](../31_Encoder_Trial/Overlay/benchmark.csv) · Changed identities (local)

## Reproducibility

[Recovery manifest and instructions](../29_Cache_Recovery/README.md) · Readback status (local) · File-level inventory (local) · [Summary checks](audit.py)

The reference replay matched every native-decoded photo decision and all 1,604 trigger areas on the 559 positive screen photos. Every one of the 194 earlier reviewed masks was also checked for exact region alignment. The research predictor reproduced 608 photo-verifier scores across all alerted photos and passed five direct image checks. No fresh photographs, downloads or synthetic labels were used.


All 801 recovered paths passed final readback. The 48 original probability maps and 28 held-out prediction files matched historical SHA-256 digests. The other 725 entries passed source, structure or replay checks and received new digests. The recovery also matched all 5,268 recorded training-view hashes. The recovered paths account for 17.01 GB of logical file data.
