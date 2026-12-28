# Boundary training protocol

The objective, schedule and score are defined by [boundary.py](boundary.py) before the first optimization step. This file documents that code during training. No evaluation image is read by training or selection.

## Inputs

The training roster is the same 477 photos previously used for the extended encoder study. It comprises 71 dense blast masks, 93 marked brown-spot competitors, 95 partially annotated positive masks and 218 source-labelled healthy photos. Healthy sources are 132 earlier and 54 additional Islam images plus 32 AACS images. No new synthetic image augmentations enter this round. Each view is a 512 × 512 full image. Splits and known pixels follow the earlier study. Responses on unlabelled parts of partially annotated photos never enter any supervised term.

The A encoder stays fixed and is identical across snapshots. Reuse the 391 original training and 30 development feature caches from round 13 with four backbone scales and an image-detail input. [prepare.py](prepare.py) verifies the training manifest, healthy source hashes and encoder lock before computing all five feature arrays and teacher maps for the remaining 86 training photos. Only the Pyramid decoder receives gradient updates.

## Optimization

Use six passes over every training photo, 33 AdamW steps per pass, random seed 1517, peak rate 0.00006 with cosine decay to 0.000003, weight decay .01 and gradient norm clip 5. Each batch contains all four groups. Training mode includes head dropout. A feature cache and teacher probabilities are deterministic given the input.

The operating threshold is .90. Let u equal the predicted logit minus log(9) so the local boundary objective has its midpoint at this threshold.

* On dense blast masks use positive-weight 3 BCE plus soft Dice, then add .12 times the mean of positive BCE on the inner two-pixel band and negative BCE on the outer two-pixel band using u. Add .018 times positive BCE on thin pixels removed by a 3 × 3 binary opening, also using u. All morphological neighborhoods are eight-connected.
* Add .032 times component-normalized positive BCE on dense masks. A component gets weight 1 at area ≥512, 1.75 below 512, and 2 at area ≤64. Average inside each component, then normalize component weights per photo.
* Add .042 times the partially labelled loss, combining .6 component-normalized and .4 pixel-averaged foreground BCE plus 1.25 reviewed clear-patch BCE. The two related views carry half weight. Neither boundary bands nor thin masks apply to partial images.
* Add 1.5 times one-sided squared probability drops from A on confirmed foreground pixels where A scores at least .90. Give the two positive groups equal mass.
* Marked brown-spot regions receive negative BCE weight .15. Healthy photos receive .05 uniform negative BCE plus .018 negative BCE on the 2,621 pixels scoring highest by the sum of teacher and current model probabilities, per photo and training step.

## Checkpoint rule

The 30-photo dev group contains 13 blast and 17 brown-spot photos. Select the earliest maximum of a predeclared raw prediction score over six completed epochs. The starting model is a reference and outside the candidate pool.

The score adds .50 times pooled contour F1, .30 times native pooled IoU and .20 times small-component recall. It subtracts .25 times marked brown overlap, .15 times the fraction of prior small matches lost, .20 times the fraction of prior blast photo alerts lost, and .001 per excess split. For a marked region touched by k predictions, excess splits are max(0,k−1).

The development contour is the inner one-pixel edge on the 512 grid. Use an eight-neighbor dilation of two pixels for correspondence. The independent benchmark uses its own Euclidean tolerances at both grids. These figures should be compared only within their own series. Small components have fewer than 512 pixels at native resolution. Match by maximum summed IoU one-to-one assignment followed by a .50 cutoff. Alerts use eight connected positive pixels at 128, after bilinear projection of probabilities.

## Deployment

The B branch can supply a second confidence map to the [spatial refinement rules](../Refinement/). The primary comparison is B joint against A filtered. [The benchmark protocol](../Benchmark/protocol.md) defines the release decision and diagnostic variants. The loaded training checkpoint alone does not determine release.
