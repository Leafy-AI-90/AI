# Rice blast pilot · Diagnosis on the existing photos

**The main failure is finding and outlining the right tissue.** On the 30 blast-positive photos with masks, both A_filtered and combined raise 28 photo alerts. On each grid only 21 photos have even one strict region match. On the separate 894-photo screen, we can compare alerts with photo labels but cannot verify where the model looked.

Review the missed lesions (local) · [Healthy alerts and blast misses](Screening/README.md) · [Localisation and boundaries](Lesions/README.md) · [Labels and preprocessing](Audit/README.md) · [Augmentation tests](Augmentation/Benchmark/README.md) · [Within-sample verifier](WithinSampleCV/README.md)

## 1. Most tiny lesions never reach the cutoff

A already trained with flips, quarter-turns and color jitter. Its 48 tiny regions in fully marked training masks account for only 1,990 of 827,104 positive pixels (0.24%). The 76 partial masks contribute one more tiny region. The development split used to select A contained neither tiny positives nor healthy negatives. Selection emphasized pooled area overlap and brown-spot confusion. It could not directly measure either of the two central failures. [Training and grid audit](Audit/README.md)

A_filtered remains the default. Combined is the optional research pipeline. At 512, 52.3% of A_filtered’s missed reference pixels come from two large, broadly marked photos, PS75 and PS80. Tiny lesions create a different failure that pixel totals tend to hide.

| Native 512 measure | A_filtered | Combined |
|---|---:|---:|
| Strict small matches / 133 | 23 | 26 |
| Small with any intersection / 133 | 55 | 56 |
| Tiny matches / 67 | 2 | 2 |
| Tiny with any intersection / 67 | 6 | 6 |
| Small misses with no raw A contact | 78 | 77 |
| Small misses after touching a target | 32 | 30 |

Among the 107 combined small misses, 59 had an original A peak below 0.50 and 18 reached 0.50 but stayed below 0.90 with no current contact. Of the 30 that intersected a prediction, 13 shared their best component with neighboring marks, seven were undercovered, four had excessive predicted area and six had mixed boundary errors. Splitting and cleanup do not explain those 107 under the [fixed diagnostic categories](Lesions/README.md). The tiny denominator comes from only five photos, with 55 of 67 marks on PS77 and PS78. The counts measure annotated regions, not independent plants.

## 2. Healthy alerts are often confident

The historical Rifat screen gives A_filtered 115/420 healthy-labelled alerts and 452/474 blast-labelled alerts. Combined clears two healthy alerts and retains all 452. Of the 115 healthy alerts, 106 have raw peaks of at least 0.99. The [137 error review](Screening/README.md) found 51 where the dominant response was at a margin or background intersection and 11 at a tip or narrow end. Of 22 missed blast-labelled photos, three never reached 0.90, 11 had only one to seven thresholded pixels, four had at least eight but no connected group of eight and four lost an earlier alert during filtering. A simple increase in the cutoff would leave many healthy alerts while risking weak blast signals.

## 3. Resizing and decoding change the result

- **Aspect ratio.** Preserving aspect ratio with centered padding raises pooled raw 512 IoU from 30.62% to 39.19% on the 30 positive pairs. Small matches fall from 20 to 15 (seven lost, two gained) and tiny from one to zero. On the seven narrow photos, pooled IoU rises from 7.89% to 21.51% while strict region matches fall from 15 to 6 of 54. PS75 and PS80 include broad pale or yellow regions, unlike annotations limited to visible lesion bodies and rims. Aspect test (local) · Source comparison (local)
- **JPEG handling.** The historical screen uses reduced JPEG decoding where available. The live default uses native decoding. With native decoding both pipelines flag 451 instead of 452 blast photos, losing three earlier IDs and gaining two. Healthy alerts change from 115 to 114 for A_filtered and from 113 to 111 for combined. The changed flags involved reduced JPEG decoding. None was among the ten EXIF-rotated cases. This changes the interpretation of live numbers. Decoder totals (local) · Changed photos (local)

## 4. More views reveal a scale trade-off

Averaging original, flipped and rotated A views lowers A_filtered healthy alerts from 115 to 110 but trades seven earlier blast alerts for seven new ones. Native small matches fall from 23 to 18. Even counting every success across the three individual views, 103 of 133 small targets remain unmatched. Combined with mean A falls from 452 to 450 blast alerts.

On the 48 mask pairs, 2× detail crops help some tiny targets while losing larger ones. A single retrospective test kept combined masks intact and added isolated small zoom regions on already alerting photos. Native small matches rose from 26 to 36 without losing a combined match. **Every gain came from PS77 or PS78.** Only three originals are at least 1024 pixels along both axes, and they contain 61 of 67 tiny references. [Source dimensions and map generation](Augmentation/INFERENCE.md). Of 93 additions, 63 landed entirely outside marked regions. Unmatched predictions rose from 127 to 210. The [augmentation results](Augmentation/Benchmark/README.md) support testing native-detail crops alongside full-frame context in future training on these samples. The trials measured inference behavior and do not establish a retraining gain.

## 5. Screening labels did not provide a safe veto

A separate [five-fold study](WithinSampleCV/README.md) tested two alert verifiers using the existing Rifat labels. Grouping 894 images into 881 visual groups, purging nearby IDs and calibrating within training folds reduce direct leakage. The grouping cannot establish plant identity. Only the 567 existing alerts supply training candidates, so these verifiers cannot recover earlier misses. Both variants kept all 115 healthy alerts and dropped Rifat0332. These internal results are separate from the original 894-photo benchmark.

No new images were collected. The segmentation weights and selected default (local) were unchanged. The diagnostic comparisons reuse known samples and cannot establish field performance.
