# Leafy AI posttraining diagnostics

## 0. Split integrity

**None of 161 RiceLeafDiseaseBD evaluation photographs, and no member of their recorded same leaf groups, appeared among 841 R2 training photographs.** Direct ID overlap, connected component overlap across 261 edges in [pairs.csv](https://github.com/Leafy-AI-90/AI/blob/astra-outlines-round2/data/astra_outlines_round2/pairs.csv), and overlap after thumbnail grouping each equalled 0. Unrecorded related views remain possible.

I reconstructed Colab split columns from [saved groups](../data/rice_round2_split.csv). SHA256 prefix `a1cd3d5cff6b75a1` matched all 9 checkpoint versions. Six original training photos conflicted with validation groups. R2 used 174 original photos plus 632 Bangladesh and 35 Paddy Doctor photos. Of 2,352 polygons, 131 fell below 15 px. Of 2,221 eligible polygons, 391 stayed in holdouts. Training used 1,743 Bangladesh and 87 Paddy Doctor polygons.

## Findings

* R2 reached **70.43% IoU** on all 161 Bangladesh photographs and **80.60%** on 96 without unresolved marks. Keep 70.43% as primary estimate.
* R2 lost **18.61 points** externally versus R0. RBNet drove this decline. PlantSeg improved. R2 missed entire lesions and parts of visible cores, so halo conventions alone cannot explain external performance.
* Test common leaf scale next. This report contains evaluation only. No training or checkpoint changes.

All scores use native pixels and threshold 0.85 unless specified. Tables show seed means followed by seeds 0, 1 and 2 in parentheses unless seeds have separate columns. Dataset properties have no seed dependence.

## 1. Unresolved marks and Bangladesh scores

Each cell gives percentage and 95% confidence interval. I pooled pixel counts within each seed and averaged 3 seed scores. I resampled photographs 10,000 times with replacement using NumPy seed 42, shared draws across seeds and models, and percentile limits. For paired subset changes I filtered each full draw to its clean members. Intervals measure photo sampling variation conditional on these seeds. They do not adjust for related photos within validation.


| Run | Photos | Metric | Mean [95% CI] | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|---|---|
| R0 | All 161 | IoU | 37.50 [32.50, 42.74] | 38.73 [33.37, 44.21] | 37.33 [32.02, 42.94] | 36.45 [31.48, 41.61] |
| R0 | All 161 | Dice | 54.54 [49.05, 59.88] | 55.83 [50.05, 61.32] | 54.36 [48.50, 60.08] | 53.43 [47.89, 58.77] |
| R0 | All 161 | Precision | 39.87 [34.35, 45.66] | 41.90 [35.87, 48.13] | 39.61 [33.79, 45.84] | 38.11 [32.74, 43.65] |
| R0 | All 161 | Recall | 86.55 [82.90, 89.75] | 83.66 [79.22, 87.55] | 86.63 [83.00, 89.78] | 89.36 [86.05, 92.22] |
| R0 | Clean 96 | IoU | 40.17 [34.16, 46.25] | 42.20 [36.29, 48.13] | 38.87 [32.09, 46.02] | 39.43 [32.94, 45.77] |
| R0 | Clean 96 | Dice | 57.30 [50.90, 63.24] | 59.35 [53.25, 64.98] | 55.98 [48.59, 63.03] | 56.56 [49.56, 62.80] |
| R0 | Clean 96 | Precision | 42.52 [36.00, 49.23] | 45.47 [38.98, 52.02] | 41.02 [33.65, 48.96] | 41.08 [34.24, 47.81] |
| R0 | Clean 96 | Recall | 88.12 [82.63, 92.51] | 85.44 [78.91, 90.72] | 88.14 [82.58, 92.61] | 90.78 [86.15, 94.49] |
| R2 | All 161 | IoU | 70.43 [64.81, 75.44] | 70.38 [64.98, 75.25] | 70.14 [64.19, 75.37] | 70.78 [65.13, 75.88] |
| R2 | All 161 | Dice | 82.65 [78.65, 86.00] | 82.62 [78.77, 85.88] | 82.45 [78.19, 85.96] | 82.89 [78.88, 86.29] |
| R2 | All 161 | Precision | 80.91 [74.27, 86.34] | 82.71 [76.54, 87.71] | 80.28 [73.02, 86.23] | 79.73 [73.14, 85.23] |
| R2 | All 161 | Recall | 84.52 [80.36, 88.06] | 82.52 [77.89, 86.52] | 84.73 [80.86, 88.08] | 86.32 [82.31, 89.61] |
| R2 | Clean 96 | IoU | 80.60 [77.56, 83.50] | 80.32 [77.19, 83.31] | 80.20 [76.60, 83.45] | 81.28 [78.58, 83.83] |
| R2 | Clean 96 | Dice | 89.26 [87.36, 91.01] | 89.09 [87.13, 90.90] | 89.01 [86.75, 90.98] | 89.67 [88.01, 91.21] |
| R2 | Clean 96 | Precision | 90.64 [88.20, 92.73] | 91.85 [89.76, 93.71] | 90.16 [86.84, 92.76] | 89.92 [87.62, 91.95] |
| R2 | Clean 96 | Recall | 87.93 [84.99, 90.51] | 86.49 [83.21, 89.38] | 87.90 [84.79, 90.56] | 89.42 [86.79, 91.70] |

* R0 clean minus full IoU in points was **2.66 (3.47, 1.54, 2.98)**. Paired 95% interval for mean change was [-2.40, 8.08]
* R2 clean minus full IoU in points was **10.17 (9.94, 10.06, 10.49)**. Paired 95% interval for mean change was [5.23, 15.70]
* R2 minus R0 on all 161 in points was **32.93 (31.65, 32.81, 34.33)**. Paired 95% interval was [27.41, 38.12]
* R2 minus R0 on clean 96 in points was **40.43 (38.13, 41.33, 41.85)**. Paired 95% interval was [34.91, 45.46]

The 65 flagged photographs account for **75.92 (76.41, 75.55, 75.79)%** of R2 false positive pixels against current labels. Removing these photos raises measured precision much more than recall. A real lesion left unlabelled can count against precision. Exclusion also changes image difficulty and lesion mix. Only adjudicating those same photos and rescoring frozen predictions would identify how much missing ground truth costs.

## 2. External diagnosis

### 2a. Mask boundaries and missed regions

I checked SHA256 against results.csv for all 9 checkpoints. Saved photograph counts reproduced all 252 native metric rows, including clean subsets and thresholds. I verified all 14 external image and raw mask pairs against notebook hashes. I regenerated R2 probabilities from each saved encoder and decoder with native 256 px tiles on CPU. Compared with saved GPU totals, predicted area and true positive area each differed by 1, 0 and 1 pixel for seeds 0, 1 and 2 respectively. Tables use saved GPU counts except component overlap, which uses regenerated masks.

I inspected 14 full frame triptychs and enlarged crops of each largest labelled region. Each row showed clean photo, cyan reference and magenta R2 seed 0 prediction. The sheet stayed local to keep source imagery outside Git. Visual findings describe colour and geometry. Photographs cannot establish tissue softness.


| Set | Photos | R0 IoU % | R1 IoU % | R2 IoU % | R2 precision % | R2 recall % |
|---|---|---|---|---|---|---|
| All | 14 | 37.99 (36.77, 38.98, 38.22) | 1.98 (2.06, 1.81, 2.06) | 19.38 (19.31, 19.32, 19.53) | 86.46 (86.74, 84.62, 88.04) | 19.99 (19.90, 20.02, 20.06) |
| RBNet | 5 | 48.96 (46.55, 49.86, 50.46) | 1.17 (1.20, 1.06, 1.24) | 13.23 (13.45, 12.32, 13.93) | 96.36 (96.82, 93.23, 99.03) | 13.29 (13.51, 12.43, 13.95) |
| PlantSeg | 9 | 23.42 (23.85, 23.90, 22.53) | 16.36 (16.63, 17.27, 15.18) | 28.20 (27.71, 29.33, 27.56) | 80.84 (80.87, 80.17, 81.48) | 30.23 (29.65, 31.63, 29.40) |

RBNet supplies 60.45% of reference pixels and **65.51 (65.26, 66.19, 65.07)%** of false negatives. R2 had zero overlap with **87.00 (88.00, 87.00, 86.00)** of 168 external regions. Those entirely missed regions account for **43.55 (42.63, 48.60, 39.43)%** of missed pixels. A boundary adjustment cannot recover a region with no predicted pixels.

PlantSeg 148 and google_0002 visibly include yellow tissue beyond dark rims. The latter connects separate centres through a broad discoloured patch. RBNet 094012, 094532 and 103255 show missed brown cores or long ends even where labels follow lesions closely. The area imbalance quantifies undercoverage, not its cause. Different conventions contribute in some images. Assigning an exact halo penalty requires independent dark tissue outlines.

#### Reference area divided by predicted area

Values above 1 mean smaller predictions. Pooled ratios divide sums within each seed. Median ratios weight photos equally. One empty prediction per seed makes its ratio undefined. For medians below I omit that photograph and retain it in pooled scores.


| Set | Pooled ratio | Median finite photo ratio |
|---|---|---|
| External | 4.32 (4.36, 4.23, 4.39) | 3.00 (3.14, 2.87, 2.99) |
| Bangladesh | 0.96 (1.00, 0.95, 0.92) | 1.01 (1.04, 1.01, 0.99) |

| External ID | Mean | Seed 0 | Seed 1 | Seed 2 | Visual check |
|---|---|---|---|---|---|
| PS_rice_blast_148 | 2.09 | 1.97 | 1.93 | 2.36 | Reference extends beyond rings into yellow tissue |
| PS_rice_blast_24 | 3.30 | 3.78 | 3.26 | 2.86 | Left lesion much longer in reference |
| PS_rice_blast_54 | 3.05 | 3.14 | 2.86 | 3.16 | Reference extends around blurred rim |
| PS_rice_blast_69 | 2.51 | 2.64 | 2.26 | 2.64 | Merged pale regions and off target predictions |
| PS_rice_blast_85 | 2.54 | 2.56 | 2.39 | 2.66 | Broad streaks extend beyond predicted centres |
| PS_rice_blast_google_0002 | 5.49 | 5.53 | 5.30 | 5.63 | Yellow band bridges several centres |
| PS_rice_blast_google_0059 | 1.78 | 1.82 | 1.86 | 1.67 | Partial coverage of elongated spots |
| PS_rice_blast_google_0076 | undefined | undefined | undefined | undefined | Small reference at edge, no prediction |
| PS_rice_blast_google_0094 | 1.80 | 1.66 | 1.96 | 1.77 | Reference includes tissue beyond thin tips |
| RB_IMG_20250324_094012 | 7.83 | 7.35 | 8.87 | 7.28 | Only part of long brown centre covered |
| RB_IMG_20250324_094104 | 2.87 | 2.75 | 2.87 | 2.99 | Margin lesion partly covered, other regions missed |
| RB_IMG_20250324_094532 | 13.97 | 13.54 | 17.64 | 10.72 | Long dark mark largely missed |
| RB_IMG_20250324_103137 | 63.98 | 59.26 | 25.30 | 107.38 | Large edge region missed |
| RB_IMG_20250324_103255 | 10.44 | 12.43 | 8.86 | 10.01 | Pale spindle with visible brown rim mostly missed |

### 2b. Lesion scale

I rasterised original training masks using pinned RiceSeg masks and reviewed replacements, then added eligible native polygons from training photographs. Diameter is equivalent circle diameter, 2√(area/π), per 8 connected foreground region. Merged marks count once. Values show median [quartile 1, quartile 3] in native pixels. Region counts need not equal biological lesion counts.


| Source | Regions | Diameter in pixels |
|---|---|---|
| Training | 2624 | 21.69 [15.05, 35.58] |
| Original | 794 | 17.41 [11.99, 27.05] |
| Bangladesh | 1743 | 24.67 [16.77, 38.79] |
| Paddy Doctor | 87 | 19.96 [16.53, 25.47] |
| External | 168 | 30.72 [19.23, 47.22] |
| PlantSeg | 128 | 24.41 [17.29, 37.01] |
| RBNet | 40 | 65.20 [35.31, 94.54] |

Training 95th percentile was 59.36 px. Only 4 external regions exceeded training maximum of 138.65 px. Yet 30 regions above 59.36 px held 71.74% of external labelled area and **73.21 (73.06, 73.64, 72.92)%** of missed pixels. Recall was 18.35 (18.42, 17.90, 18.75)% above this cutoff and 24.15 (23.65, 25.41, 23.40)% at or below it. Scale mismatch concentrates risk, especially on RBNet. Smaller regions also have low recall. The missed pixel share is not a causal effect size.

### 2c. Threshold sweep

I pooled all 14 external photographs at each saved operating point. No thresholds were fitted.


| Threshold | IoU % | Precision % | Recall % |
|---|---|---|---|
| 0.30 | 22.83 (22.57, 22.83, 23.08) | 81.13 (80.11, 79.63, 83.66) | 24.11 (23.90, 24.25, 24.17) |
| 0.50 | 21.76 (21.56, 21.72, 22.00) | 82.96 (82.51, 81.28, 85.11) | 22.78 (22.59, 22.86, 22.88) |
| 0.70 | 20.62 (20.47, 20.58, 20.80) | 84.73 (84.71, 82.94, 86.55) | 21.41 (21.25, 21.49, 21.50) |
| 0.85 | 19.38 (19.31, 19.32, 19.53) | 86.46 (86.74, 84.62, 88.04) | 19.99 (19.90, 20.02, 20.06) |

Moving from 0.85 to 0.30 gains **3.44 (3.26, 3.51, 3.56) points** of IoU and costs 5.33 (6.62, 4.99, 4.38) points of precision. Recall remains near 24%. This gain falls below the prespecified 4 point guide. Threshold alone leaves most undercoverage unexplained.

### 2d. Appearance


I verified native source files by hash. For each photo I computed mean Pillow greyscale brightness, mean HSV saturation (both 0 to 255), and variance of 4 neighbour greyscale Laplacian. Each row reports median [quartile 1, quartile 3] across photos. Sharpness also responds to image scale, noise and edges.


| Source | Photos | Brightness | Saturation | Laplacian variance |
|---|---|---|---|---|
| Training | 841 | 119.26 [111.89, 126.69] | 117.94 [94.16, 148.23] | 135.02 [75.73, 255.58] |
| Original | 174 | 126.37 [114.36, 135.94] | 118.44 [102.58, 136.93] | 102.63 [44.98, 231.23] |
| Bangladesh | 632 | 117.84 [111.82, 124.34] | 116.01 [89.76, 148.91] | 132.83 [77.51, 239.35] |
| Paddy Doctor | 35 | 120.16 [111.80, 129.57] | 170.06 [131.25, 203.14] | 568.47 [342.40, 874.69] |
| External | 14 | 112.16 [46.06, 128.78] | 100.63 [51.82, 136.19] | 114.71 [82.59, 469.84] |
| PlantSeg | 9 | 121.70 [116.52, 145.05] | 118.04 [94.82, 154.59] | 408.50 [113.11, 571.66] |
| RBNet | 5 | 34.27 [19.06, 35.67] | 50.24 [48.80, 77.67] | 79.76 [70.06, 106.76] |

RBNet has large black backgrounds. As a sensitivity check, excluding exactly black pixels moves median RBNet brightness from 34.27 to 84.20 versus 119.26 in training. Saturation changes from 50.24 to 183.32 versus 117.94. Whole frame saturation therefore reverses direction after background exclusion. This check does not isolate leaf tissue. PlantSeg has mixed backgrounds and relatively high edge variance.

### Interpretation

The strongest measured pattern is source dependent loss of recall on RBNet. R0 used whole frames resized to 256 px. R1 kept the same training photographs but used native tiles. RBNet IoU collapsed in R1 before new masks entered training. R2 partially recovered it. RBNet frames span 4,041 to 4,583 px along their long axis, against 300 px in original training. Tiling changes visible context and effective scale together. R0 also distorts aspect ratios. This comparison cannot isolate which change matters most.

A broader annotation convention plausibly contributes on PlantSeg. It cannot account for all missed regions on RBNet. Lowering threshold recovers 3.44 points in this sample. Most of the deficit remains unexplained causally. Mask definitions, lighting, framing and lesion scale covary. Their contributions cannot be added or inferred from 14 photos. In particular, comparing full versus clean Bangladesh scores cannot quantify annotation cost on external photos.

## 3. Proposed experiment awaiting approval

**Rescale by visible leaf width before tiling, with frozen R2 weights.** Use one prespecified target width, the median apparent blade width from a fixed sample of training photos. Measure width perpendicular to the blade at 3 unobstructed locations without consulting lesion masks or predictions. Use the median visible blade width on multi blade photos. Prespecify original scale for unmeasurable frames and flag these in results. Keep all 14 external photos and 161 Bangladesh controls.

Resize isotropically, tile at 256 px, restore stitched probabilities to native geometry, then apply 0.85. Compare each seed with unchanged R2 on identical photos. Report paired photo bootstrap intervals and separate RBNet and PlantSeg recall, precision and IoU. Expect greater recall on RBNet if lesion scale drives misses. Little change would weaken that explanation. This is exploratory because these validation images informed the hypothesis. I did not run this experiment.

## Appendix. Per photo area ratios for Bangladesh

Each row uses the same ratio as section 2a. Ratios below 1 indicate excess predicted area.


| ID | Mean | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|---|
| blast_1000 | 1.02 | 1.13 | 0.94 | 0.99 |
| blast_1003 | 1.09 | 1.20 | 1.12 | 0.96 |
| blast_1005 | 2.06 | 2.32 | 2.29 | 1.58 |
| blast_1006 | 1.42 | 1.59 | 1.51 | 1.17 |
| blast_1007 | 1.12 | 1.31 | 1.11 | 0.95 |
| blast_101 | 1.11 | 1.18 | 1.07 | 1.07 |
| blast_1036 | 1.12 | 1.11 | 1.14 | 1.11 |
| blast_1044 | 0.07 | 0.07 | 0.07 | 0.07 |
| blast_1060 | 0.92 | 1.03 | 0.88 | 0.85 |
| blast_1075 | 1.02 | 1.14 | 0.94 | 0.98 |
| blast_1092 | 1.05 | 1.06 | 1.05 | 1.03 |
| blast_1112 | 0.88 | 0.95 | 0.84 | 0.85 |
| blast_1135 | 1.04 | 1.04 | 1.03 | 1.05 |
| blast_1138 | 0.85 | 0.88 | 0.84 | 0.83 |
| blast_1175 | 0.91 | 0.92 | 0.91 | 0.88 |
| blast_1182 | 0.39 | 0.40 | 0.39 | 0.38 |
| blast_1183 | 1.05 | 1.09 | 1.01 | 1.03 |
| blast_1192 | 1.25 | 1.29 | 1.34 | 1.12 |
| blast_1193 | 1.02 | 1.02 | 1.03 | 1.02 |
| blast_1197 | 0.96 | 0.97 | 1.05 | 0.86 |
| blast_1226 | 1.27 | 1.47 | 1.16 | 1.17 |
| blast_1227 | 1.26 | 1.43 | 1.17 | 1.18 |
| blast_1230 | 1.08 | 1.06 | 1.07 | 1.11 |
| blast_1236 | 1.61 | 1.71 | 1.93 | 1.18 |
| blast_1237 | 1.17 | 1.22 | 1.17 | 1.14 |
| blast_1238 | 1.19 | 1.25 | 1.20 | 1.14 |
| blast_1240 | 1.16 | 1.23 | 1.16 | 1.10 |
| blast_125 | 1.06 | 1.03 | 1.15 | 1.00 |
| blast_1266 | 0.05 | 0.06 | 0.03 | 0.05 |
| blast_1267 | 0.20 | 0.33 | 0.08 | 0.19 |
| blast_1269 | 1.11 | 1.47 | 0.68 | 1.18 |
| blast_1278 | 0.55 | 0.49 | 0.63 | 0.54 |
| blast_128 | 1.03 | 1.05 | 1.03 | 1.02 |
| blast_1299 | 0.91 | 0.91 | 0.92 | 0.90 |
| blast_1300 | 0.94 | 0.91 | 0.96 | 0.94 |
| blast_1324 | 1.09 | 1.53 | 0.77 | 0.97 |
| blast_136 | 1.08 | 1.20 | 1.05 | 1.00 |
| blast_137 | 1.65 | 1.72 | 1.76 | 1.45 |
| blast_145 | 0.66 | 0.76 | 0.63 | 0.59 |
| blast_149 | 0.96 | 0.98 | 0.97 | 0.93 |
| blast_15 | 0.92 | 0.94 | 0.89 | 0.92 |
| blast_16 | 1.46 | 1.61 | 1.37 | 1.41 |
| blast_164 | 0.94 | 0.97 | 0.94 | 0.90 |
| blast_173 | 1.85 | 2.06 | 1.70 | 1.79 |
| blast_175 | 0.65 | 0.69 | 0.71 | 0.54 |
| blast_177 | 0.80 | 0.80 | 0.82 | 0.78 |
| blast_197 | 0.97 | 0.99 | 0.96 | 0.96 |
| blast_206 | 1.07 | 1.13 | 1.06 | 1.01 |
| blast_207 | 0.76 | 0.80 | 0.76 | 0.71 |
| blast_212 | 0.89 | 0.96 | 0.91 | 0.80 |
| blast_219 | 1.15 | 1.18 | 1.11 | 1.15 |
| blast_22 | 0.90 | 0.93 | 0.88 | 0.90 |
| blast_221 | 0.93 | 0.95 | 0.93 | 0.91 |
| blast_224 | 0.50 | 0.54 | 0.48 | 0.46 |
| blast_231 | 0.76 | 0.80 | 0.75 | 0.74 |
| blast_232 | 1.15 | 1.23 | 1.07 | 1.16 |
| blast_237 | 0.10 | 0.12 | 0.09 | 0.10 |
| blast_238 | 0.92 | 0.96 | 0.95 | 0.84 |
| blast_24 | 1.09 | 1.12 | 1.10 | 1.06 |
| blast_250 | 1.11 | 1.15 | 1.11 | 1.06 |
| blast_252 | 1.00 | 1.09 | 0.99 | 0.92 |
| blast_256 | 2.22 | 2.89 | 2.11 | 1.66 |
| blast_258 | 0.90 | 0.94 | 0.92 | 0.85 |
| blast_260 | 0.56 | 0.58 | 0.56 | 0.54 |
| blast_27 | 1.00 | 0.98 | 1.02 | 0.99 |
| blast_271 | 1.23 | 1.28 | 1.24 | 1.18 |
| blast_272 | 1.11 | 1.13 | 1.12 | 1.08 |
| blast_277 | 1.04 | 1.07 | 1.06 | 1.00 |
| blast_278 | 0.99 | 1.01 | 1.00 | 0.97 |
| blast_279 | 1.11 | 1.14 | 1.12 | 1.07 |
| blast_284 | 1.05 | 1.08 | 1.01 | 1.06 |
| blast_287 | 1.13 | 1.22 | 1.06 | 1.12 |
| blast_29 | 1.14 | 1.21 | 1.10 | 1.09 |
| blast_296 | 1.04 | 1.05 | 1.02 | 1.03 |
| blast_303 | 1.00 | 1.01 | 0.99 | 0.99 |
| blast_304 | 0.98 | 0.99 | 0.97 | 0.98 |
| blast_31 | 0.91 | 0.92 | 0.94 | 0.88 |
| blast_311 | 0.96 | 0.97 | 0.96 | 0.95 |
| blast_316 | 0.98 | 0.99 | 0.99 | 0.96 |
| blast_319 | 0.72 | 0.75 | 0.71 | 0.69 |
| blast_33 | 0.95 | 0.97 | 0.96 | 0.92 |
| blast_336 | 0.83 | 0.86 | 0.88 | 0.76 |
| blast_342 | 0.84 | 0.85 | 0.85 | 0.82 |
| blast_343 | 0.97 | 0.98 | 0.97 | 0.96 |
| blast_344 | 1.06 | 1.08 | 1.06 | 1.03 |
| blast_346 | 0.88 | 0.87 | 0.90 | 0.87 |
| blast_348 | 0.90 | 0.91 | 0.94 | 0.87 |
| blast_35 | 1.05 | 1.09 | 1.04 | 1.01 |
| blast_358 | 1.08 | 1.11 | 1.06 | 1.07 |
| blast_367 | 0.90 | 0.89 | 0.91 | 0.90 |
| blast_369 | 0.93 | 0.95 | 0.92 | 0.91 |
| blast_373 | 1.03 | 1.05 | 1.03 | 1.02 |
| blast_386 | 1.10 | 1.12 | 1.09 | 1.09 |
| blast_392 | 1.02 | 1.04 | 1.04 | 0.96 |
| blast_397 | 0.89 | 0.91 | 0.89 | 0.87 |
| blast_399 | 1.00 | 1.03 | 0.99 | 0.99 |
| blast_40 | 1.09 | 1.14 | 1.07 | 1.05 |
| blast_401 | 1.01 | 1.04 | 0.99 | 1.01 |
| blast_405 | 0.98 | 1.01 | 1.00 | 0.95 |
| blast_406 | 0.72 | 0.73 | 0.66 | 0.76 |
| blast_421 | 1.04 | 1.06 | 1.08 | 0.98 |
| blast_429 | 0.81 | 0.81 | 0.82 | 0.80 |
| blast_433 | 1.01 | 1.00 | 1.01 | 1.02 |
| blast_436 | 1.10 | 1.14 | 1.09 | 1.06 |
| blast_438 | 0.51 | 0.57 | 0.52 | 0.43 |
| blast_45 | 1.12 | 1.18 | 1.15 | 1.02 |
| blast_452 | 0.80 | 0.84 | 0.82 | 0.75 |
| blast_459 | 1.15 | 1.16 | 1.16 | 1.13 |
| blast_482 | 1.09 | 1.12 | 1.07 | 1.08 |
| blast_488 | 1.00 | 1.05 | 0.98 | 0.97 |
| blast_489 | 1.50 | 1.63 | 1.41 | 1.47 |
| blast_501 | 1.02 | 1.04 | 1.03 | 0.99 |
| blast_506 | 1.35 | 1.31 | 1.39 | 1.36 |
| blast_517 | 0.85 | 0.97 | 0.69 | 0.88 |
| blast_52 | 1.12 | 1.09 | 1.13 | 1.15 |
| blast_528 | 0.97 | 1.03 | 0.96 | 0.92 |
| blast_529 | 0.81 | 0.85 | 0.80 | 0.77 |
| blast_538 | 0.89 | 0.93 | 0.88 | 0.86 |
| blast_539 | 0.85 | 0.76 | 0.90 | 0.89 |
| blast_548 | 1.02 | 1.05 | 1.01 | 1.00 |
| blast_588 | 1.07 | 1.08 | 1.09 | 1.03 |
| blast_59 | 0.84 | 0.88 | 0.88 | 0.75 |
| blast_60 | 1.13 | 1.18 | 1.14 | 1.06 |
| blast_603 | 1.06 | 1.07 | 1.08 | 1.04 |
| blast_619 | 0.40 | 0.43 | 0.38 | 0.39 |
| blast_62 | 1.03 | 1.06 | 1.05 | 0.98 |
| blast_627 | 0.89 | 0.90 | 0.87 | 0.89 |
| blast_63 | 1.06 | 1.08 | 1.06 | 1.04 |
| blast_64 | 1.16 | 1.19 | 1.13 | 1.16 |
| blast_666 | 1.25 | 1.28 | 1.23 | 1.23 |
| blast_673 | 1.03 | 1.06 | 1.01 | 1.02 |
| blast_692 | 1.64 | 1.76 | 1.76 | 1.39 |
| blast_696 | 0.98 | 0.94 | 1.02 | 0.98 |
| blast_702 | 0.96 | 0.99 | 0.95 | 0.94 |
| blast_71 | 0.98 | 1.01 | 0.96 | 0.97 |
| blast_713 | 0.63 | 0.66 | 0.62 | 0.60 |
| blast_72 | 0.94 | 0.98 | 0.94 | 0.89 |
| blast_753 | 1.22 | 1.26 | 1.24 | 1.17 |
| blast_758 | 1.03 | 1.07 | 1.03 | 1.00 |
| blast_76 | 0.28 | 0.30 | 0.27 | 0.28 |
| blast_786 | 2.01 | 2.29 | 2.18 | 1.55 |
| blast_787 | 1.04 | 1.07 | 1.05 | 1.01 |
| blast_789 | 0.97 | 1.00 | 0.96 | 0.94 |
| blast_814 | 1.00 | 1.02 | 1.00 | 0.98 |
| blast_821 | 0.47 | 0.37 | 0.65 | 0.40 |
| blast_83 | 1.04 | 1.03 | 1.03 | 1.06 |
| blast_838 | 1.04 | 1.06 | 1.04 | 1.02 |
| blast_842 | 1.39 | 1.41 | 1.42 | 1.33 |
| blast_843 | 1.32 | 1.33 | 1.38 | 1.26 |
| blast_845 | 1.05 | 1.07 | 1.05 | 1.03 |
| blast_849 | 1.23 | 1.22 | 1.30 | 1.16 |
| blast_860 | 0.98 | 0.99 | 1.00 | 0.96 |
| blast_869 | 1.20 | 1.31 | 1.31 | 0.99 |
| blast_889 | 1.03 | 1.05 | 1.03 | 1.03 |
| blast_912 | 0.94 | 0.95 | 0.96 | 0.89 |
| blast_92 | 1.12 | 1.08 | 1.20 | 1.10 |
| blast_930 | 0.35 | 0.37 | 0.32 | 0.34 |
| blast_938 | 1.55 | 1.48 | 1.47 | 1.70 |
| blast_967 | 1.08 | 1.11 | 1.07 | 1.07 |
| blast_983 | 1.01 | 1.13 | 0.98 | 0.92 |
| blast_99 | 0.66 | 0.69 | 0.70 | 0.58 |

## Reproducing the visual check locally

The following optional Colab cell displays all 14 triptychs using local validation files and saved R2 weights. Run after notebook setup with Drive mounted. It writes no repository files. Choose seed 0, 1 or 2.

```python
execute(r'''
from pathlib import Path
import torch, numpy as np
from PIL import Image, ImageDraw
from torchvision import models
from rice_external import validation
from rice_transfer import Pyramid, features
device = "cuda" if torch.cuda.is_available() else "cpu"
seed = 0
folder = Path("/content/drive/MyDrive/Leafy_Retrain_v1")
ck = torch.load(folder/f"R2_{seed}.pt", map_location="cpu", weights_only=True)
enc = models.mobilenet_v3_large(weights=None).features[:16]
net = Pyramid()
enc.load_state_dict(ck["encoder"])
net.load_state_dict(ck["decoder"])
enc.to(device).eval()
net.to(device).eval()
@torch.no_grad()
def predict(enc, net, im, native):
    if not native:
        im = im.resize((256, 256))
    q = np.zeros((im.height, im.width), np.float32)
    boxes = [
        (x, y, min(x + 256, im.width), min(y + 256, im.height))
        for y in range(0, im.height, 256)
        for x in range(0, im.width, 256)
    ]
    for off in range(0, len(boxes), 8):
        part = boxes[off : off + 8]
        a = np.stack([np.asarray(im.crop((x, y, x + 256, y + 256))) for x, y, _, _ in part])
        f = features(
            enc, torch.from_numpy(a).permute(0, 3, 1, 2).to(device, dtype=torch.float32) / 255
        )
        for b, (x, y, r, d) in zip(net(f).sigmoid()[:, 0].cpu().numpy(), part):
            q[y:d, x:r] = b[: d - y, : r - x]
    return torch.from_numpy(q)[None, None]



sheet = Image.new("RGB", (1800, 14*320), "#111111")
for j, r in enumerate(validation(Path("external").resolve()).itertuples()):
    im = Image.open(r.photo).convert("RGB")
    ref = np.asarray(Image.open(r.mask)) > 0
    pred = predict(enc,net,im,True).numpy().squeeze() >= 0.85
    ImageDraw.Draw(sheet).text((4,320*j),r.id,fill="white")
    for k, (m,color) in enumerate([(None,None),(ref,(0,240,255)),(pred,(255,55,185))]):
        a = np.array(im)
        if m is not None:
            a[m] = .6*a[m] + .4*np.array(color)
        tile = Image.fromarray(a)
        if tile.height > tile.width:
            tile = tile.transpose(Image.Transpose.ROTATE_90)
        tile.thumbnail((596,296))
        sheet.paste(tile,(600*k,320*j+20))
sheet.save("/content/external_review.png")
''')
from IPython.display import Image as DisplayImage, display
display(DisplayImage(filename="/content/external_review.png"))
```
