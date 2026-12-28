# Matched results for the reviewed data

Review the 23 changes (local) · [Training method](README.md) · Same 116 small regions (local)

The 512 input model matched 27 of the original 116 small regions, compared with 8 of 116 for the new 256 control. Against All95 it gained 20 targets and lost 2. The 116 targets occur in just 14 photos. For targets of only one to four pixels, it still matched only 2 of 52. The earlier encoder retained the best pooled overlap.

The saved 512 model also produces many isolated predictions at full output resolution. Of 1,140 unmatched components on the 30 blast photographs, 932 were single pixels. Some reflect fragmented edges. Counting raw components as lesions would be misleading. See examples (local) and component counts (local). No cleanup filter was applied to any reported score.

## 128 × 128 evaluation grid

| Model | Cutoff | Small matched | Tiny matched | Unmatched predictions | Blast IoU | Brown overlap |
|---|---:|---:|---:|---:|---:|---:|
| Earlier encoder | 0.80 | 7 / 116 | 0 / 52 | 108 | 32.50% | 0.00% |
| Earlier All95 | 0.85 | 9 / 116 | 0 / 52 | 96 | 29.95% | 0.24% |
| Reviewed 256 | 0.85 | 8 / 116 | 0 / 52 | 93 | 30.18% | 1.20% |
| Reviewed 512 | 0.90 | 27 / 116 | 2 / 52 | 129 | 30.80% | 0.12% |

## 512 × 512 evaluation grid

| Model | Cutoff | Small matched | Tiny matched | Unmatched predictions | Blast IoU | Brown overlap |
|---|---:|---:|---:|---:|---:|---:|
| Earlier encoder | 0.80 | 8 / 133 | 0 / 67 | 221 | 32.13% | 0.01% |
| Earlier All95 | 0.85 | 9 / 133 | 0 / 67 | 210 | 29.41% | 0.15% |
| Reviewed 256 | 0.85 | 10 / 133 | 0 / 67 | 215 | 29.67% | 1.17% |
| Reviewed 512 | 0.90 | 20 / 133 | 1 / 67 | 1140 | 30.62% | 0.11% |

Small means fewer than 32 pixels on the 128 grid. Tiny means at most four pixels. Both cutoffs scale with the area of the evaluation grid. Region counts change on resampling. Unmatched predictions count candidate regions on the 30 blast photos without a qualifying match. Brown overlap measures the fraction of annotated brown-spot pixels flagged as blast.

## Secondary image screen

| Model | Blast-labelled photos flagged | Healthy-labelled photos flagged |
|---|---:|---:|
| Earlier encoder | 402 / 474 (84.81%) | 83 / 420 (19.76%) |
| Earlier All95 | 400 / 474 (84.39%) | 71 / 420 (16.90%) |
| Reviewed 256 | 363 / 474 (76.58%) | 54 / 420 (12.86%) |
| Reviewed 512 | 456 / 474 (96.20%) | 136 / 420 (32.38%) |

The photo screen measures whether the model flagged any connected patch of at least eight pixels. Neither a flagged leaf nor a blank mask establishes infection status.

## Saved checkpoints

- Reviewed 256 (local) selected epoch 3 with cutoff 0.85. All 240 photos contributed in every epoch including the 76 reviewed masks.
- Reviewed 512 (local) selected epoch 3 with cutoff 0.9. All 240 photos contributed in every epoch including the 76 reviewed masks.

The paired runs used the same seed, batches, training masks and optimization settings. Only input resolution was deliberately varied. The final cutoffs were chosen separately on the same 30 development images. Earlier checkpoints differed in training data and schedules. These are pilot comparisons on a reused benchmark.
