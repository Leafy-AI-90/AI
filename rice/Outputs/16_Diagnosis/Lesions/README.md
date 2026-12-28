# Where marked lesions go missing

Open the visual diagnosis (local) · All targets (local) · Paired identity changes (local) · All counts (local) · Photo-level errors (local) · [Main report](../README.md)

**The dominant small-target failure is a weak or absent response in the original A map.** A_filtered misses 110 of 133 native small references. Of those, 78 never intersect a raw pixel at 0.90 and 32 touch a prediction but fail the one-to-one match. None of the 110 disappeared solely because of filtering. Combined still misses 107. Of those, 77 have no raw contact and 30 touch a prediction. A peak here refers to the original A map even when interpreting combined. Its other inputs can change the outcome.

## Small target diagnosis at both grids

Tiny targets are included. Columns after Hit give one assigned reason per missed target. Every row sums to N when adding hits and the reason columns. Touch includes hits.

| Method | Grid | N | Touch | Hit | Removed | Weak | Below cutoff | Assignment | Merge | Split | Under | Excess | Mixed |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_raw | 128 | 116 | 53 | 27 | 0 | 46 | 17 | 0 | 6 | 0 | 15 | 4 | 1 |
| A_filtered | 128 | 116 | 51 | 27 | 2 | 46 | 17 | 0 | 6 | 0 | 13 | 4 | 1 |
| combined | 128 | 116 | 52 | 34 | 2 | 46 | 16 | 0 | 7 | 0 | 5 | 4 | 2 |
| A_raw | 512 | 133 | 55 | 20 | 0 | 59 | 19 | 0 | 10 | 9 | 9 | 3 | 4 |
| A_filtered | 512 | 133 | 55 | 23 | 0 | 59 | 19 | 0 | 10 | 0 | 11 | 4 | 7 |
| combined | 512 | 133 | 56 | 26 | 0 | 59 | 18 | 0 | 13 | 0 | 7 | 4 | 6 |

## Which sizes dominate each error

| Method | Size at 512 | N | Touch | Hit | No contact | Missed reference pixels | Photos |
|---|---|---:|---:|---:|---:|---:|---:|
| A_raw | tiny | 67 | 6 | 1 | 61 | 1471 | 5 |
| A_raw | small_other | 66 | 49 | 19 | 17 | 6637 | 14 |
| A_raw | larger | 106 | 86 | 40 | 20 | 303347 | 28 |
| A_filtered | tiny | 67 | 6 | 2 | 61 | 1448 | 5 |
| A_filtered | small_other | 66 | 49 | 21 | 17 | 6398 | 14 |
| A_filtered | larger | 106 | 84 | 40 | 22 | 297997 | 28 |
| combined | tiny | 67 | 6 | 2 | 61 | 1426 | 5 |
| combined | small_other | 66 | 50 | 24 | 16 | 5684 | 14 |
| combined | larger | 106 | 85 | 42 | 21 | 295125 | 28 |

At 512 the tiny references occupy at most 64 pixels, other small references 65–511 and larger references 512 or more. At 128 the corresponding bands are 1–4, 5–31 and at least 32. Both grids come from the same photos. Resampling can alter connected regions, so a shared region number across grids does not establish identity.

- PS78 has 41 tiny references and PS77 has 14. Together they account for 55 of 67 native tiny references. Neither A_filtered nor combined strictly matches any of those 55. All 67 come from just five photos. The two hits are on RB11 and RB13.
- Larger annotations account for 297,997 of A_filtered’s 305,843 missed pixels at 512. PS75 and PS80 alone contribute 159,997, or 52.3%. Source-scale comparison (local). PS80 #2 contains 105,714 reference pixels. Only three meet the raw cutoff. PS75 #4 has one of 6,033. Although these contacts disappear in cleanup, even keeping those few pixels could not produce a strict hit.
- Only three of A_filtered’s 17 native split misses reach IoU 0.50 if all touching predicted pieces are united mathematically. This uses reference knowledge and does not demonstrate deployable gain. PS79 #5 is one example. A split count alone understates how much tissue is also missing.
- On each grid, 21 of the 30 blast-positive mask photos have a strict match for both methods, even though 28 of 30 raise alerts. The 18 other pairs are brown-spot challenges, excluded from these lesion totals.

## Where predicted area falls

| Method | Prediction category at 512 | Components | Pixels | Outside markings | Inside markings |
|---|---|---:|---:|---:|---:|
| A_filtered | matched | 63 | 107123 | 12638 | 94485 |
| A_filtered | no_overlap | 36 | 10726 | 10726 | 0 |
| A_filtered | multiple_targets | 4 | 3526 | 989 | 2537 |
| A_filtered | split_piece | 50 | 27938 | 514 | 27424 |
| A_filtered | one_target | 46 | 35381 | 4732 | 30649 |
| combined | matched | 68 | 107681 | 12057 | 95624 |
| combined | no_overlap | 37 | 12864 | 12864 | 0 |
| combined | multiple_targets | 5 | 4182 | 1240 | 2942 |
| combined | split_piece | 44 | 36780 | 1118 | 35662 |
| combined | one_target | 41 | 28542 | 4067 | 24475 |

Of the 136 unmatched A_filtered predictions, only 36 entirely miss every annotation. Others have some contact but fail assignment or IoU. Compared with A_filtered, combined covers 3,608 additional reference pixels in net terms and adds 1,747 pixels outside the markings. A reference may omit real tissue or include a broad discolored halo. Pixel disagreement alone cannot settle biological diagnosis. See [annotation and decoding audit](../Audit/README.md).

## How reasons were assigned

Strict matches maximize summed component IoU and then require IoU of at least 0.50. Foreground uses eight-neighbor connections. For remaining targets the first applicable condition below supplies the reason. These describe visible failures and cannot prove what caused the network to learn them.

1. If there is no current contact, Removed records prior raw contact, Weak indicates an original peak below 0.50 and Below cutoff means 0.50 to under 0.90. The 0.50 split is descriptive. Neither model threshold changed. Scores are uncalibrated.
2. A candidate reaching IoU 0.50 without a strict match is an assignment conflict. A best component touching several marked regions counts as a merge. Multiple pieces touching one target count as a split if the earlier rules do not apply.
3. With only one component and one target, Under means less than half the marked area was covered. Excess means less than half the prediction lies within the target. Mixed means both fractions are at least half while IoU stays below half.
4. The separate prediction table classifies unmatched components in order of no contact, contact with multiple targets, fragment of a split target or contact with just one target. Neither unmatched predictions nor pixel differences are equivalent to false photo alerts.

The viewer (local) displays the reference, raw A, A_filtered, combined and the [post-hoc add-only zoom test](../Augmentation/Benchmark/README.md). The latter was evaluated separately. The 30 paired photos are displayed after square resizing. Dashed boxes locate one region. Use the full-image button to inspect context.

Component details (local) · Outside area (local) · Missed area by reason (local) · Verification (local) · [Source](diagnose.py) · [Reproduce](run.ps1)
