# Phone experiments

See [follow up training results](public_pilots.md) for PlantDoc, greens, lettuce, visible yellowing, leaf outlines and expanded rice segmentation.

Base commit `be2e3057f50486ae5d82d2922e191dff4a080d60`. Existing presets stay intact. Main contained dataset preparation and backbone loading. Phase 5 and 7 branches contained EfficientNet pretraining for different experiments. This branch uses existing ArchiveDataset, image_transform, load_backbone and grouped_folds. No sensor fusion or label remapping.

## Reproduce from repository root

Use README installation with Python 3.12 and CPU PyTorch. Keep raw data, review exports, weights and new images outside Git. Use fresh run directories. Archive and checkpoint downloads require internet.

```bash
python -m pip install py7zr==1.1.4
python scripts/download_models.py
python scripts/download_datasets.py
python scripts/prepare_datasets.py
python scripts/check_dataset_batches.py
python -m pytest -q
python scripts/smoke_test.py
python scripts/phone_baseline.py --epochs 6 --size 160 --workers 0 --out runs/phone
python scripts/rice_pairs.py
python scripts/rice_pilot.py
python scripts/phone_review.py
```

## Validation record

24 December 2026. CPU run with seed 42, PyTorch 2.9.1, TorchVision 0.24.1. Recreated audit matched tracked JSON. Checksum verification covered both archives and all 3 ImageNet backbones. Test files only entered upstream integrity checks. No test scores or fitting on test images.

* PlantVillage had 54,305 images across 38 classes, 34,704 training, 8,602 validation and 10,999 test. SHA256 identified 21 repeat files beyond first occurrences. PlantDoc had 2,578 images across 28 labels, 1,855 training, 461 validation, 226 test and 36 quarantined across 18 groups. PlantDoc had 12 repeat files. Separate PlantDoc batch check only. See [provenance and licences](datasets.md).
* Run `runs/phone` used ImageNet V2 MobileNetV3 Large with frozen convolution layers and frozen batch normalization statistics. Cached 960 dimensional embeddings from bicubic 160 × 160 inputs with ImageNet normalization and no augmentation. Trained classifier only with AdamW, batch 64 and learning rate 0.001. Epoch 1 scored 95.08% accuracy and 93.19% macro F1. Highest validation macro F1 occurred at epoch 4 of 6, with 95.04% macro F1 and 96.34% accuracy, 8,287 correct. Tomato early blight recall was 66.67%. Accuracy applies to public archive images only.
* See `training.csv`, `model.json`, `confusion.csv` (source rows and predicted columns), `metrics.csv`, `PlantVillage.jpg` and `review_candidates.csv`. All 315 disagreements need interpretation. 56 had model confidence above 95%. Source labels remain unchanged. Known groups stay intact. Visual duplicates and unverified plant IDs can still inflate validation results.
* Run `runs/rice` matched 5,932 class and filename pairs with equal dimensions, including 4,624 at 300 × 300. RGB JPEG masks become binary PNG at luminance 128. 4,794 distinct photo hashes remained. 1,096 duplicate groups had differing mask areas. Compare approved masks against photos before reuse.
* Rice grouping connects exact hashes and thumbnail correlations above 0.92 under 8 rotations and reflections. Filename families are recorded separately. Similarity groups can miss edited copies or join unrelated frames. Group assignment preceded review. Inspected 40 random training and 20 validation overlays across 4 source classes, then screened 175 representative Blast and Brownspot overlays for visible local spots. Broad yellow regions, ambiguous boundaries, repeated looking scenes and uncertain examples were excluded conservatively. [Pilot selection](../data/rice_review.csv) records visual screening only. No expert signoff or disease verification.
* Small dilated CNN at 128 × 128 used 88 training images and 25 validation images. AdamW, 20 epochs, 4 validation thresholds. Best pooled validation pixel IoU was 48.15% at epoch 19 and threshold 0.50. TP 7908, FP 5086, FN 3428, TN 393178. Validation influenced model selection. See `pilot.json`, `thresholds.csv`, `predictions.png` with input, source mask and prediction. No independent local plant estimates. For local validation, lock decisions first, use blinded leaf masks for area denominators and match predicted connected components one to one to manual components at IoU ≥ 0.5. Score plant sensitivity and specificity with independent positive and symptom free controls. Require ruler in leaf plane for size claims.

Rice sources, both CC BY 4.0. [P K Sethy, Rice Leaf Disease Image Samples V1](https://doi.org/10.17632/fwcj7stb8r.1) and [K M S Zinsou and V R Houndji, RiceSeg V1](https://doi.org/10.17632/92jc6w6mcy.1). Previews resize images and colour mask regions. Reuse retains upstream terms.

## Use saved checkpoints

Unpack private results into corresponding runs directories. Both inference commands expect fresh destination folders. Outputs are exploratory archive scores or visible spot overlays. Neither model is packaged for native phone deployment.

```bash
python scripts/phone_predict.py plantvillage sample.jpg runs/phone runs/scores
python scripts/phone_predict.py rice rice.jpg runs/rice runs/overlay
```

## Review and choy sum

Open `runs/review/review.html` offline. Export history before closing. Import saved JSON to resume. Proposed and approved observations stay separate. Edit saves current dropdown values. Empty fields mean unknown. Store treatment supply separately from measured tissue nitrogen. Review outcomes cannot verify disease or deficiency.

For practice, copy [template](../data/phone_annotations.csv) outside Git. Supply image_id, photo path, leaf_id and angle for 10 leaves × 3 angles. Add x, y, width, height in pixels relative to upright image for leaf only region, excluding card. Use fixed holder, lightbox, same phone and 24 patch chart. Run `python scripts/phone_review.py --csv practice.csv --practice --out runs/practice`. Review all overlays. Chart failure leaves correction unavailable. Glare and yellow proposals use uncalibrated screening rules. Inspect blur, framing and lost yellow margins manually. Practice records stay outside training.

For study use `python scripts/choy_phone.py views.csv lab.csv runs/choy`. Both tables require sample_id, plant_id, leaf_id, day and date. Views need 3 distinct angle values per sample, source equal to study, reviewer_status Accept or Edit, corrected_photo and approved_mask paths. Supply optional fixed feature columns prefixed imagenet_ and plantvillage_ for paired representation comparisons. Lab rows need treatment_n_pct, reference_method and independent tissue_n or chlorophyll with matching tissue_n_unit or chlorophyll_unit. Use globally unique plant and sample IDs. Average RGB and Lab features over angles per leaf, group all plant dates together in 5 treatment stratified folds and fit scaling and ridge inside training folds only. Report pooled held out R² and RMSE separately by day and outcome. Planned 25 plants and 75 leaf samples still require lab records. No choy sum scores yet.
