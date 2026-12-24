# Rice spot segmentation

24 December 2026. Public image pilot. Compare visible spot masks on held out images. Plant identities and physical scales are unknown. No claims about verified diagnoses, lesion diameter, unseen plants or phone camera performance.

## Results

Pyramid achieved highest pooled mask overlap on 25 validation images. Decoder gave higher overall pixel sensitivity. Pyramid improved overlap on 19 validation images, including 10 of 11 Blast images.

| Method | Pooled IoU | Blast IoU | Brownspot IoU | Pixel sensitivity | Precision | Matched spots | Challenge IoU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 50.26% | 46.69% | 60.17% | 67.69% | 66.12% | 55 / 89 | 10.38% |
| Decoder | 60.99% | 57.75% | 69.99% | 76.60% | 74.96% | 64 / 89 | 51.86% |
| Pyramid | 62.00% | 60.45% | 66.56% | 74.62% | 78.56% | 64 / 89 | 52.03% |
| Decoder x4 | 60.59% | 57.16% | 69.64% | 73.87% | 77.12% | 67 / 89 | 48.41% |
| Pyramid x4 | 61.40% | 59.66% | 66.50% | 73.02% | 79.42% | 64 / 89 | 52.35% |

For Blast, Pyramid matched 38 of 55 reference components compared with 28 for Original. It proposed 71 regions, including 33 unmatched predictions. On 9 challenge photos, Pyramid matched only 12 of 38 reference components. Avoid relying on this pilot for tiny spots. Check [dataset attribution](datasets.md) before reusing outputs.

Selected runs were runs/rice_transfer at epoch 8 and threshold 0.70, and runs/rice_pyramid at epoch 7 and threshold 0.85. Original denotes runs/rice_more. See runs/rice_compare and runs/rice_challenge for exports. Primary table uses 128 × 128 scoring. At 300 × 300, original single view IoU was 49.59%, Decoder 61.01% and Pyramid 62.07%.

## What changed

1. Original model used 3,833 parameters on 128 × 128 images. Both new models use frozen MobileNetV3 Large ImageNet V2 features at strides 2, 4, 8, 16 and 32. Both include RGB detail and accept 256 × 256 images. CPU runs used Python 3.12, Torch 2.9.1, TorchVision 0.24.1 and seed 42.
2. Decoder uses progressive upsampling with skip connections, 291,572 trainable parameters and 2 cached orientations. Training used original 176 images for 22 epochs. Full weights include 2,816,432 frozen encoder parameters.
3. Pyramid projects 5 feature maps to common resolution, fuses features and upsamples with pixel shuffle. It uses 22,144 trainable parameters plus same frozen encoder. Training used 180 images for 24 epochs with 4 cached orientations and brightness and colour variation in 2 views. Training data, model and augmentation changed together, so comparisons cannot isolate effects of manual annotation.
4. Both runs used AdamW with learning rate 0.002, cosine decay to 0.00006, weight decay 0.01, batches of 8, positive pixel weight 3, binary cross entropy plus soft Dice loss and gradient norm limit 5. Each epoch considered fixed thresholds 0.30, 0.50, 0.70 and 0.85. Highest pooled validation IoU selected checkpoint and threshold. Validation scores can overestimate future performance.

## Visual review

Review covered original 176 training overlays and 30 additional training candidates from similarity groups outside original selection. [Decision log](../data/rice_refinement.csv) covers 30 candidates and 8 exclusions. Pyramid drops 8 potential lookalikes from training, adds 6 source masks and adds 6 approximate outlines traced by eye. Two candidates resembled validation photo BLAST2_049. Both were excluded. No reference masks changed. Original raw files remain intact.

Trace coordinates use 360 × 360 previews with origin at upper left, alternating x and y, and vertical bars between polygons. These approximate visible regions need external review. Related views can still escape grouping. Augmented copies and multiple photos of individual leaves do not constitute independent plants.

## Evaluation

Original, Decoder and Pyramid share 25 validation images, including 11 labelled Blast and 14 labelled Brownspot. All training runs use separate file hashes, filename families and visual similarity groups from these images. Validation labels stayed fixed. Original baseline and Decoder have less conservative visual screening than Pyramid. Check [research limits and sources](phone.md).

Primary comparison uses 128 × 128 masks for consistency with initial baseline. Decoder and Pyramid average bilinearly resized probability values before thresholding where needed. Additional 300 × 300 results compare with original mask dimensions. Original inference resizes its binary prediction using nearest neighbours. New inference resizes probabilities before thresholding. Four view mode averages probabilities for original, horizontal, vertical and combined reflections after restoring orientation. It uses 4 forward passes at unchanged threshold.

For individual spot counts we match connected regions using 8 neighbours and one to one assignment at IoU ≥ 0.50. Tiny isolated mask pixels count as components. Counted regions need not correspond to distinct biological lesions. Pixel sensitivity counts covered reference pixels. Pooled IoU weights large regions more heavily. See summary.csv and per_photo.csv inside each evaluation folder.

Challenge evaluation uses previously unselected validation candidates with no matching filename families, photo hashes or visual groups in either training or primary validation selection. These photos came from same public source, underwent earlier visual screening and include uncertain boundaries. Keep this check separate from primary metrics. It does not establish independent test performance.

## Reproduce

Use [setup](phone.md) and [original runs](public_pilots.md). Existing runs/rice/pairs.csv, runs/rice/validation_spot.csv, runs/rice_more/manifest.csv and original pilot checkpoint are required for comparisons. Use fresh output directories.

```bash
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python scripts/rice_transfer.py
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/rice_transfer.py --refined --name rice_pyramid --variants 4 --epochs 24
python scripts/rice_compare.py evaluate runs/rice_compare runs/rice_transfer runs/rice_pyramid
python scripts/rice_compare.py evaluate runs/rice_challenge runs/rice_transfer runs/rice_pyramid --challenge
```

## Offline inference

Extract results into project root. Inference requires only corresponding model.json and spot.pt with installed dependencies. Each command creates mask.png, overlay.png and inference.json at fresh output location. PyTorch models remain research prototypes. No native phone export or performance benchmark.

```bash
python scripts/rice_compare.py predict runs/rice_pyramid leaf.jpg runs/prediction
python scripts/rice_compare.py predict runs/rice_transfer leaf.jpg runs/prediction_four --views 4
```
