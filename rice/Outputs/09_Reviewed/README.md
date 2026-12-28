# Second review and supervised training

Review the edits (local) · Zoom in on added marks (local) · Offline package (local) · Review manifest (local)

## How to review

Open the second review page. The three panels show the unmarked image, the previous outline in orange and the revised outline in cyan. Click to enlarge. The new gallery uses a separate browser storage key and a new filename, Leafy_review_round2.csv. Export the CSV to preserve decisions. It contains the hash of each new mask. Nothing in the review page launches training.

- There are 23 proposed revisions. Nineteen were excluded entirely from training. Rifat0437, Hasan0085, Hasan0092 and Hasan0290 had accepted original outlines plus notes asking for additions. Their original approvals were used. The added marks are pending.
- Three rows have unchanged masks. The previous interface disallowed Accept for a held item. The notes on Hasan0078, Hasan0176 and Hasan0253 explicitly approved the existing marks. I treated those notes as approvals. Hasan0181 requested an extra spot and remains in revision. No automatic decision was inferred for that addition.
- Hasan0074 and Hasan0078 may depict the same leaf. Both stay on the training side and each receives half weight in the auxiliary loss. No claim of 240 independent plants is made.
- Seventeen revision photos contain more than one connected mark after editing. Across the 23 pending photos there are 65 marked regions, including 42 new separate regions. At the available resolution a small addition can touch an existing spot and become one component. Check the ambiguous edge on BD1011, the upper tip on Hasan0027 and the faint left speck on Hasan0013.
- The new marks on Hasan0034 and Hasan0040 overlapped 13 and 29 old clear pixels. Both photographs were outside the training pool. The conflict audit (local) records the proposed clear patches after subtracting the previous and revised marks with a one-pixel margin. These draft files are isolated under Review/ProposedClear. All other unreviewed pixels stay unknown.

## Training mechanics

This is supervised learning in PyTorch. The computer takes a photograph, predicts a probability for each pixel, compares it with the available marks and adjusts learned weights. The SegFormer B0 encoder builds four scales of features. The Pyramid decoder turns them into one map that can contain any number of spots. The vision system does not generate text or depend on an LLM when predicting. Language-model agents helped trace the draft masks and implement and check the experiments. Your written notes guided the edits. Only photographs and pixel targets went into the image loss.

A useful distinction is the difference between visible marks and their cause. A predicted region locates a visual pattern resembling labelled symptoms. It cannot confirm fungal identity. Each connected component is a region in an image. It need not equal one biological lesion.

## What entered both runs

Your saved CSV (local) · Decision audit (local) · 76 training masks (local) · 26 follow-ups (local)

Both runs started from the original run02 weights and reused 71 masked blast photos and 93 competing brown-spot photos. Adding 33 Bangladesh, 32 Hasan and 11 Rifat approvals gave 240 training photos. The 76 revisions to earlier weak labels were used exactly once each per epoch. The earlier All95 model was only a comparator. Starting from run02 avoids inheriting the pending partial annotations in All95.

- The 71 original masks train the positive class with weighted cross-entropy and soft Dice. The model receives a penalty for predicting blast on marked brown-spot pixels. For each additional accepted image, only marked positives and previously reviewed clear tissue receive an auxiliary loss. The accepted outlines are not exhaustive labels for the whole frame. Pixels just outside a boundary are not necessarily taught as negative.
- CPU training used four epochs, 30 batches per epoch, eight images per batch. Both resolutions used seed 123, identical image order, flips, rotations and colour changes. AdamW updated the encoder at 0.00004 and the decoder at 0.0005 initially, with cosine decay, gradient clipping and weight decay. The competing and partial loss weights were 0.12 and 0.025. This is one paired training run per resolution.
- The 30 development images selected the epoch and probability threshold by pooled IoU minus half the brown overlap. All four encoder stages were checked for nonzero changes. Earlier model files and the reserved 22-image test set were untouched.
- Only 11 of the approved additions have native Rifat files. The other 65 use compact previews. Upsampling changes the amount of space occupied by a tiny mark in the network. It cannot recover details lost in compression or downsampling.

## Evaluation

The four-model comparison (local) uses the previous 48 photos, including 30 blast-labelled and 18 brown-spot photos. Each model keeps its selected threshold. Earlier model outputs at the original 128 grid were reproduced exactly. The primary small-region measure counts one-to-one matches with at least 50% intersection over union on the same 116 reference regions (local). A second grid at 512 uses a correspondingly scaled area cutoff. Resampling changes the number of reference components to 133. Compare only within each grid.

Visual comparison of all 116 (local) shows the reference in cyan followed by each model in order. Green predictions qualified as matches to that target. Pink predictions did not. All regions in each prediction crop take the colour of the selected target's outcome.

The secondary photo check (local) flags at least eight connected predicted pixels on the 128 grid. These 894 photos come from a collection also used for some training. A flag can land at the wrong place. This diagnostic cannot establish field accuracy.

## Reproducibility

[Training implementation](Training/reviewed.py) · Checkpoint audit (local) · [Evaluation](Code/eval_fixed.py) · [Comparison script](Code/comparison.py)

The local prediction command below uses the existing Leafy AI Python environment. Run from the Leafy AI directory with real input and a fresh output path. The white pixels in the PNG are candidate symptoms at the model's native input resolution. The lower-resolution benchmark regrids probabilities before thresholding.

```powershell
.\Outputs\09_Reviewed\Code\predict.ps1 -Model res512 -Image .\leaf.jpg -Output .\leaf_mask.png
```

The model names are res256, res512, encoder and all95. Attribution and dataset links are preserved in the [source register](../01_Report/Journals.md) and the review ZIP.
