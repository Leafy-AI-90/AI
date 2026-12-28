# Hard-negative training protocol

Locked before benchmarking. A is the unchanged 512 px SegFormer B0 plus Pyramid model from 12_Augmentation. The incumbent A filtered also runs the frozen 256 px context network and existing bright_union_debris filtering.

## Two arms

Start each from the same A. Train only the Pyramid decoder. No encoder update, no input augmentation. Cache the five input feature tensors including four encoder levels and one normalized image-detail level. Same ordered batches, random seed 123 and stochastic head behavior. AdamW with weight decay .01 and a cosine schedule from .00003 down to .000002, norm cap 5. Each of eight epochs contains 33 batches, exposing all 391 training photos once. No gradients on dev or any test photo.

Each epoch uses 71 fully supervised blast images, 93 brown-spot competitors (only marked pixels), 95 approved partial blast images (foreground and known clear patches only) and 132 reviewed healthy images as negatives. Two related approved views retain half weight each.

The dense objective uses weighted BCE plus soft Dice. Each foreground component contributes equal mass within a photo to an auxiliary positive BCE. On approved images combine this equal-component term and per-pixel BCE equally, plus 1.25 times clear-patch BCE. Both positive sources apply one-sided squared probability retention on ground-truth positives scoring at least .90 under teacher A. Loss adds .025 dense component, .035 approved and .75 retention to the main dense term.

* Control uses per-image uniform negative BCE, weighted .15 brown and .065 healthy.
* HN splits these same weights into uniform and mined portions. For brown use .12 uniform and .03 mined. For healthy use .02 uniform and .045 mined. Select the top 1% per image within known negative pixels (rounded, at least one) by mean of frozen teacher and detached current student probability. Student probabilities during training include training-mode stochastic effects.

The comparison isolates this joint change in negative weighting across both negative sources under the same training and checkpoint-selection process. It cannot separate the two negative sources or their individual coefficients. If selected epochs differ, duration also differs for the final checkpoints. The control omits mining and otherwise uses the same objective.

## Checkpoint selection

Run all eight epochs in each arm. Choose the earliest maximum of the development score at .90 on the 128 grid across those eight, independently for each arm. Development comprises 13 blast and 17 brown-spot photos. Score equals pooled blast IoU less .5 times annotated brown overlap, .1 times fraction of A-covered dev target regions completely lost and .1 times fraction of alerted dev blast images lost. Coverage here requires any overlap. It is a retention penalty, distinct from strict benchmark region matching. Any-alert connectivity uses eight neighbors and at least eight pixels.

## Inference and comparison

Use verification.py for HN and control. Raw and filtered replace A with the student. The remaining modes retain A filtered and can only veto a whole frame. A 128 grid alert must be absent in the raw student mask at .90, and A filtered must have some activity at 128. Let the local region include every pixel within two eight-neighbor dilations of that activity.

* **verify** requires both a local student maximum below .90 and a local 256 context maximum below .85.
* **context** requires only the local context test in addition to the shared conditions.
* **two_cue** requires only the local student test in addition to the shared conditions.

Primary candidate is HN verify. Veto decisions apply to both 128 and 512. No retuning after any evaluation. Other modes are diagnostics. The baseline remains the default unless primary passes the independent selection gates.

