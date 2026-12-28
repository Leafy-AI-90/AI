# Historical model audit

No training, benchmark threshold adjustment or sealed test access occurred here. All eight prior SegFormer B0 candidates have complete segmentation comparisons (local), fragment counts (local) and secondary screening results (local).

- run01 means the original selected contrast_42 checkpoint. previous means run02 contrast_123. The remaining six names are the original run folders.
- The 48 mask pairs consist of 30 blast-labelled and 18 brown-spot photos. Small and unmatched counts use the 30 blast-labelled images only. Brown overlap measures the fraction of marked brown-spot pixels flagged. The 128 grid has 116 small references, while the 512 grid has 133 due to resampling. Compare within each grid. Predictions are thresholded after bilinear probability resizing, using the saved cutoff for every model.
- The secondary diagnostic uses 474 blast-labelled and 420 healthy-labelled photos. The flag criterion is an eight-connected region of at least eight pixels at 128 resolution. Some models saw other photos from this collection. Flagging any region on a positive photo does not guarantee accurate localization.
- All older model outputs missing from the reviewed comparison were reconstructed from saved weights. The 128 thresholded prediction masks for run01, previous, head_only and with_annotations matched the archived probabilities exactly. For the other four models, existing masks and scores were used. All 48 identifiers and all 894 screen IDs and labels were checked against the common lists. The earlier screen records were reused where available and run01 was run on the fixed screen. Fragment counts were independently recalculated for all eight checkpoints. The four models in the earlier comparison had identical aggregate results.

## Separate historical evidence

Internal trials (local) aggregates saved per-image logs for all 12 seed and ensemble entries across run01 and run02. Two selected entries also appear in comparison.csv. These are unadjusted 128-grid diagnostics. Repeated evaluation on this benchmark limits model selection claims.

Original generic runs (local) contains the supplied Original, Decoder, Decoder x4, Pyramid and Pyramid x4 per-photo aggregates on available partitions and original scoring grids. The source log does not break down small-spot counts. The individual predictions cannot be recovered by counting the marks in comparison illustrations.

The archived MobileNetV3-Large Pyramid checkpoint was an exception because the complete encoder and decoder weights were available. Mask results (local), fragment results (local) and photo screen (local) use the same definitions as the B0 results. This model intentionally predicted both disease categories and covered 74.88% of the marked brown pixels. Its performance is a reference for generic spot segmentation. Its old cutoff was chosen with primary validation data. No new approval was inferred from any score.

## Reproduction

Use the project PostTraining Python environment with PYTHONPATH including RicePilot/Training, RicePilot/Training/.deps, Outputs/06_Code and Outputs/09_Reviewed/Code. Use HF_HUB_OFFLINE=1 and PYTHONDONTWRITEBYTECODE=1. The parent folder and previous evaluation modules remain unchanged. Run baselines.py then consolidate.py. For the generic reference use generic.py screen then mobile_tables.py. The generic evaluator implements the archived encoder operations with PyTorch using the verified state dictionary and weights_only loading. No archived scripts were executed. Exact TP, FP, FN and TN counts were verified independently on all 48 mask pairs before running the photo screen.
