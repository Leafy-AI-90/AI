# Independent audit of the second approval round

**Decision files, image and mask integrity, training split, logged exposures and checkpoint checks passed.** The audit covers the selected neural checkpoint. It does not validate classification performance or any postprocessing rule.

## Verified

- Compared the two exported decision files from Downloads with the frozen copies and both earlier review registers. All 95 incoming IDs are unique. The newer export covers every row with a first-pass note or a non-accept decision, including 23 revisions and three confirmations. The remaining 69 original masks were directly accepted. For all four acceptances with requested additions, the accepted target remains inside its approved replacement.
- Matched the training input hashes to the reviewed image and mask files. Independently rebuilt the clear-patch mapping, including Rifat's source coordinates. Hasan0034 and Hasan0040 previously had 13 and 29 clear pixels inside new marks. No overlap remains in any approved mask, at original size or at 512. No unmarked image area is automatically labelled negative in the approved-image loss.
- Counted 137 eight-connected regions across the 95 approved masks. Each image retained its component count at 512. Resizing the references to 128 produced 128 total components, with both mergers or losses and splits. This check concerns training targets and has a different denominator from the benchmark.
- Checked the 164 inherited fit IDs against the frozen split. All 259 training file hashes were distinct and disjoint from the 30 development, 48 segmentation evaluation, ten quarantine, 22 reserved-test and 894 screening records. Used test metadata only. No reserved-test pixels were loaded. The available original-source hashes for the compact images were checked too.
- Confirmed the prior reviewed 512 weights were loaded. Two epochs each logged all 259 IDs once in 33 batches, giving 518 exposures. Every batch contained blast examples, competing brown-spot examples and reviewed targets in the loss function's expected order. Confirmed the possible repeated views Hasan0074 and Hasan0078 received weight 0.5 each.
- Epoch 2 had the highest development IoU minus half the brown overlap at 0.90. The selected checkpoint contains 518 training exposures. Its hash matched the lock, all saved parameters were finite and the decoder and all four encoder stages changed. The audit recomputed these checks without retraining.

## Limits

The files represent photo IDs. Different photos may show the same plant. A luminance correlation screen of training versus development, primary, challenge, external and quarantined images found a maximum of 0.912 across rotations and flips at 32 square. Visual inspection of four flagged base pairs (local) showed similar framing but different visible targets. This screen cannot rule out every near duplicate.

No performance threshold was selected in this audit. Comparing multiple downstream candidates against a reused benchmark remains exploratory. The screening collection also contributes different photos to training. Preserve the sealed test for a future locked evaluation.

Verified file digests and counts (local) · Per-image component counts (local)
