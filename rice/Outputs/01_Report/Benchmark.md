# Benchmark | Rice blast visual segmentation

## Decision

Keep the **encoder** checkpoint as the leading mask candidate for further validation. Keep **all95** as a separate candidate where reducing false alerts matters. The two experiments answer different questions. Updating the encoder improved the observed mask overlap. Adding sparse, mostly interior labels did not improve it further. The model still misses much of the marked area.

## Original comparison, repeated on the same 48 photos

All previous probabilities reproduced exactly. Counts cover 30 blast-labelled photos and 18 brown-spot photos. IoU is the number of correctly marked pixels divided by all pixels marked by the reference or the model. Pooled IoU weights larger regions more heavily. Larger values are better.

| Checkpoint | Primary 11 | Challenge 5 | External 14 | Pooled 30 | Matched / 220 | Brown overlap 18 |
|---|---:|---:|---:|---:|---:|---:|
| Previous run02 | 48.83% | 30.27% | 17.79% | 29.29% | 42 | 0.90% |
| Decoder only | 51.64% | 29.64% | 17.74% | 29.96% | 44 | 0.90% |
| Full fine-tune | **54.13%** | **35.42%** | **20.00%** | **32.50%** | 52 | **0.00%** |
| Full plus partial labels, 80 seen | 51.73% | 22.33% | 17.60% | 28.57% | 51 | 1.32% |
| Full plus all 95 | 51.84% | 27.03% | 18.95% | 29.95% | **54** | 0.24% |

Matched regions use one-to-one assignment of eight-connected components at IoU of at least 0.50. Brown overlap is the share of marked brown-spot pixels called blast. Zero on those pixels does not imply zero false alarms elsewhere. The full fine-tune matched only 7 of 116 small components under 32 pixels, compared with 8 previously and 9 for all95.

- The full fine-tune gained 3.21 percentage points over run02. Its pixel precision was 78.32% and recall was 35.71%. The corresponding all95 figures were 80.77% and 32.25%. A model can outline a few regions well and still miss many others.
- Relative to the decoder-only control, unfreezing the encoder gained 2.54 points. Both selected epoch five and cutoff 0.80 with the same starting weights, seed and base batches.
- The external score includes nine PlantSeg images and five RBNet images. PlantSeg rose from 15.06% to 17.91%, while RBNet fell from 47.35% to 43.34%. The inherited model already used other PlantSeg photos. RBNet remains a very small withheld source.
- A paired bootstrap over photos, 5,000 resamples, gave a 95% interval of +0.38 to +6.28 points for full versus previous, −0.20 to +5.26 for full versus decoder-only, and −2.79 to +6.39 for full versus previous on external images. Repeated views can make these intervals too narrow. One training seed and repeated use of the same validation benchmark limit generalization.
- At the shared cutoff 0.80, pooled IoU was 32.50% for full and 31.76% for all95. The lower 0.65 cutoff increased overlap in this retrospective analysis. It was not substituted for the development-selected cutoffs. Threshold check (local)

## Secondary check on newly downloaded images

These 894 photographs have source labels only. A flag means one connected predicted region of at least eight pixels on the 128-square grid. This exploratory rule was fixed before scoring the set. It has no physical-size calibration. A flag can fall on the wrong part of a leaf. A healthy label may be wrong.

| Checkpoint | Healthy flagged / 420 ↓ | Blast flagged / 474 ↑ |
|---|---:|---:|
| Previous | 103 (24.52%) | 397 (83.76%) |
| Decoder only | 141 (33.57%) | 431 (90.93%) |
| Full fine-tune | 83 (19.76%) | 402 (84.81%) |
| Partial labels, 80 seen | 81 (19.29%) | 422 (89.03%) |
| All 95 | **71 (16.90%)** | 400 (84.39%) |

From 1,268 deduplicated, nonconflicting source records, the screen removed the 22 traced photos or their canonical copies and another 352 visually similar images. Correlation was computed against the 15 admitted original images using normalized 32-square grayscale thumbnails across rotations and reflections. The 0.88 threshold can remove other leaves with similar backgrounds and miss crops. The screen uses reduced-resolution JPEG decoding before resizing. All five models see identical inputs. This is a same-collection diagnostic and cannot establish field sensitivity or specificity.

## Training and audit

- Architecture is a SegFormer B0 encoder with 3,319,392 trainable parameters when unfrozen. A custom Pyramid decoder adds 26,896. It projects the four feature maps and pooled RGB detail, fuses them, then upsamples to 256 square. Scoring uses 128-square probabilities and nearest-neighbour reference masks, as in the previous pilot.
- The 164-photo base pool and 30-photo development split were preserved. Training drew groups of four blast and four brown-spot images per step. It used flips, right-angle rotations and colour jitter. Brown-spot supervision penalized predictions on marked competing spots only. No extra disease class was trained. The 22 reserved test entries were not evaluated.
- Each new run started from identical run02 weights on CPU with PyTorch, seed 123, ten epochs of 16 updates. AdamW used 0.00004 for the encoder and 0.0005 for the decoder, cosine scheduling, weight decay 0.01 and gradient clipping at 5. The encoder kept stochastic layers disabled with gradients enabled in the full runs. All four stage query weights changed, and the frozen control stayed identical.
- The loss combines weighted binary cross-entropy and soft Dice for blast with a 0.12 penalty on marked brown-spot pixels. Partial runs added one reviewed photo per step with separate positive and clear-tissue losses. Unknown pixels were ignored. The two source mask conventions are normalized in [inject.py](../06_Code/inject.py). Figure masks never enter the loader.
- The first partial run used weight 0.10. Its selected checkpoint had seen 40 Hasan, 29 box-derived and 11 Rifat photos. The second used 0.025 and permitted selection only after all 95 had been seen. The selected epoch was ten. Both the weighting and selection rule changed, so their difference cannot be attributed to 15 more photos alone.
- Selection maximized development blast IoU minus half the marked brown overlap over thresholds 0.10 through 0.95. The decoder-only model had the highest development score. The full fine-tune led the reused benchmark. The latter is an exploratory candidate, with no sealed-test confirmation.
- Audit checks covered checkpoint hashes, actual selected exposure logs, 164 base IDs, all 48 prior probability maps, and direct recounts of pixel IoU. Exact file hashes were checked against known external metadata. Similarity screening used available training and benchmark images without opening reserved test images for scoring. Plant identity and near-duplicate exclusion remain incomplete.

Scores (local) · Photo details (local) · Uncertainty (local) · Screen (local) · Checkpoints (local) · Reproduction (local)

The main unresolved need is independent, expert-reviewed full outlines from the intended camera and field conditions, including healthy leaves and other causes of similar marks. A visual symptom map alone cannot confirm the fungus or detect infection before visible symptoms.
