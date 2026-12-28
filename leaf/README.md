# Leaf segmentation experiments

Read [source ledger](SOURCES.md) before using labels. See [phone inference spec](../docs/two_stage.md). No lesion code or checkpoints required.

## Reproduce

Use Python 3.12 with repository dependencies, Shapely 2 and ImageNet MobileNetV3 Large V2 weights in models/weights/mobilenet_v3_large-5c1a4163.pth. Official weight SHA256 5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997. Experiment used CPU PyTorch 2.16.0 and torchvision 0.29.2.

Start at repository root. Place original rice JPEG files under rice/ using photo_id plus .jpg, unmodified Shanghai folder at Bok_Choy_Dataset/ and Gifu images tree at cabbage/ with cultivar folders immediately underneath. CSVs already include converted polygons. To rebuild them, extract rice rows with header from leaf_outlines_v2.csv where species equals Oryza sativa, then run scripts/leaf_import.py with paths to original Shanghai zip, Gifu annotation.json and extracted rice CSV, in that order. Conversion replaces existing output CSVs.

    export PYTHONPATH=src
    python scripts/leaf_train.py
    python scripts/leaf_train.py --cabbage
    python scripts/leaf_audit.py
    python scripts/leaf_report.py

Each run writes split membership, decoder states and validation pixel counts per photograph. Restore decoder with Pyramid from rice_transfer and corresponding state dict. Frozen encoder is separate. Same frame preprocessing and features as rice_transfer. Threshold applies to sigmoid probability.

## Protocol

* Full RGB frames resized directly to 256 × 256. Original coordinate polygons filled with Pillow before nearest neighbour resizing. Per image targets use union of annotated polygons only
* 261 pair links copied unchanged into pairs.csv. Compute transitive closure including unselected intermediates. Hold out 20% of unique roots rounded to nearest integer per rice source with fixed shuffle seed 42. Retain original bok choy partition. Cabbage ablation holds out capture months 202111 and 202209 across cultivars and sites
* Frozen MobileNetV3 Large with Pyramid decoder. Same 24 epochs, 8 frame batches, views 0, 5, 2, 7, weighted binary cross entropy plus Dice loss, AdamW, cosine schedule, gradient clipping and fixed 0.85 threshold as rice_more_masks. Recompute frozen features per batch to limit RAM. No tiling. Seeds 0, 1 and 2 vary initialisation and minibatch sampling only
* Micro scores pool validation pixels. Rice pools both rice sources. results.csv uses 10,000 bootstrap draws with replacement at component level for rice, photograph level for bok choy and month level for cabbage. Rice draws stratified by dataset. Intervals use 2.5% and 97.5% quantiles, conditional on trained weights. Only 2 cabbage months and 10 Paddy Doctor groups limit inference. Change rows subtract baseline from ablation with identical bootstrap draws. Min and max rows describe variation across seeds
* diagnostics.csv separates subjects below 5% of frame area, larger subjects, cut status and empty predictions. These are descriptive checks. Results estimate agreement with selected masks. Marks on unlabelled foliage count as false positives

No deployed chain or validated severity measurement.
