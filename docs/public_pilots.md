# Public photo training results

24 December 2026. CPU runs with PyTorch 2.9.1, TorchVision 0.24.1 and seed 42. All scores use validation data. No independent test or phone performance claims. See [first experiments](phone.md) for PlantVillage and original rice pilot.

## Classification

| Run | Training | Validation | Correct | Accuracy | Macro F1 | Epoch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| plantdoc | 1855 | 461 | 270 | 58.57% | 57.80% | 12 |
| greens | 59 | 24 | 13 | 54.17% | 53.27% | 4 |
| lettuce | 142 | 61 | 50 | 81.97% | 80.65% | 8 |
| yellow | 127 | 59 | 49 | 83.05% | 82.19% | 7 |

Each run starts independently with frozen ImageNet V2 MobileNetV3 Large convolutions and batch statistics. We trained classifier layers on cached 960 component embeddings from 224 × 224 RGB images. AdamW used learning rate 0.001, batch size 32, inverse square root class weights and 12 epochs. Validation macro F1 selected checkpoints. Scores can overstate future accuracy. Confusion matrix rows give source labels, columns give predictions. Softmax scores lack calibration.

### Label provenance and review

* [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) supplied 28 folder labels. Existing filename and byte groups kept 226 test files outside model selection and 36 conflicting records in quarantine. [Review notes](../data/plantdoc_review.csv) document 24 highest scoring validation errors, including illustration and text overlays. Source labels and metrics stayed unchanged. Visual inspection cannot verify pathogen identity.
* [iNaturalist](https://www.inaturalist.org/taxa/341953) supplied community taxon labels for choy sum, pak choi, gai lan and lettuce. We reviewed 133 available thumbnails, retained 83 showing foliage, and split by observer. [Photo review](../data/greens_review.csv) records source URLs, licence codes, anonymous observer groups and exclusions. Species require confirmation. Choy sum included 11 training photos from 6 observations and 6 validation photos from 3 observations. Model identified 2 of 6 correctly, both from 1 observation. It confused 3 with gai lan and 1 with pak choi. Photos include noncommercial licences. Use for research, retain per photo credits and check rights before reuse. Private results include credits and links.
* [Lettuce NPK](https://www.kaggle.com/datasets/baronn/lettuce-npk-dataset) supplied 208 PNG files and 4 categories, also described in [YOLO NPK section 3.1](https://www.mdpi.com/2673-4591/58/1/31). We excluded 5 exact copies and kept similar scenes and consecutive series together by visual review before training. Plant IDs remain unknown. Cultivar, lighting and background can reveal source categories. Model recognised 14 of 18 low N examples and 3 of 4 full nutrition examples. Source categories provide no measured tissue concentration.
* [Lettuce review](../data/lettuce_review.csv) also records manually assigned visible yellow tags based on thumbnail colour. Clearly yellow areas counted as present. We omitted 17 uncertain photos and 5 repeats. Tags were assigned with access to source grouping and lack independent confirmation. Model detected 18 of 27 yellow examples and flagged 1 of 32 negatives. Lighting and natural leaf colours affect predictions. Yellowing alone cannot establish nutrient status.
* Matching low resolution photos under rotation and reflection at correlation above 0.92 found no split crossing in greens or lettuce. This check cannot rule out different views of individual plants.

## Segmentation

### Rice spots

See [follow up model comparison](rice_transfer.md) for stronger models on same validation images.

We inspected [140 further pairs](../data/rice_extra.csv) from Rice Leaf Disease Image Samples and RiceSeg, using original spot selection criteria. We accepted 94 visually and excluded 6 sharing filename families with validation records. Final training included 176 distinct photos in 110 similarity groups. Related views can occur inside training groups. Original 25 validation photos stayed fixed. See [original provenance](phone.md) for grouping limits, source credits and licences.

Expanded run used original 128 × 128 dilated CNN with independent paired horizontal and vertical flips, AdamW and 30 epochs. Validation selected epoch 30 and threshold 0.30 across 4 thresholds. Pooled pixel IoU reached 50.26% versus 48.15% previously. TP 7673, FP 3931, FN 3663, TN 394333. Pixel sensitivity reached 67.69% and specificity 99.01%. Background dominates pixel counts. These figures cannot establish detection of 1.5 mm lesions, plant level sensitivity or disease identity. Repeated validation use limits interpretation of improvement.

### Leaf outlines

We manually traced [38 approximate polygons](../data/leaf_outlines.csv) on 200 × 200 previews. Coordinates start at upper left, with alternating x and y. Initial quality review identified ambiguous or overlapping leaves. We revised selection and outlines before final fit. Researchers should independently review boundaries. We rounded bounding boxes outward and added padding using reference outlines. Model therefore assumes manual framing of 1 blade per crop. Full scene localisation remains untested.

Small encoder decoder used RGB and absolute position channels, 96 × 96 crops, paired flips, binary cross entropy and AdamW for 40 epochs. Observer split gave 23 training crops and 15 validation crops. Mean IoU reached 68.53% versus 63.96% for fixed central ellipse. Pooled IoU reached 69.32%. Mean over 5 choy sum crops reached 67.26%. Results depend on framing. Orange outlines indicate annotations and cyan outlines indicate predictions.

## Reproduce

Use existing environment and data preparation from [phone setup](phone.md). Prepare datasets and model weights first. Use fresh output directories. Public photo downloads require internet and may change. Scripts check downloaded photo hashes. Existing review data supports reproducible source labels without uploading photos to Git.

```bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
python scripts/public_photos.py greens
python scripts/public_photos.py lettuce
python scripts/train_public.py plantdoc
python scripts/train_public.py greens
python scripts/train_public.py lettuce
python scripts/train_public.py yellow
python scripts/rice_pairs.py
python scripts/rice_pilot.py --expanded
python scripts/leaf_crop.py
python -m pytest -q
```

## Run saved models

Unpack private results into repository root so files appear under runs. Use fresh destinations. Replace sample paths with photos. Choose plantdoc, greens, lettuce or yellow for archive inference. All model files are PyTorch checkpoints. No native mobile export.

```bash
python scripts/phone_predict.py archive sample.jpg runs/greens runs/greens_example
python scripts/phone_predict.py rice rice.jpg runs/rice_more runs/rice_example
python scripts/leaf_crop.py --predict framed_leaf.jpg runs/blades leaf_mask.png
```

## Choy sum nitrogen

Training requires photo to sample links, plant ID, sample ID, measured tissue nitrogen, units and reference method. Keep all views and dates of each plant together during cross validation. Use existing choy_phone.py after matching records. Keep measurements private.
