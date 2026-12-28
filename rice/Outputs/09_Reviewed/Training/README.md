# Reviewed training runs

## What learns

A photograph enters a SegFormer B0 encoder. A custom Pyramid decoder combines its four feature scales and local colour detail, then predicts one value per image pixel. The sigmoid of that value estimates resemblance to the marked regions. PyTorch computes prediction errors and gradients, and AdamW updates the vision model. No text tokens or language model enter training or inference.

## Who contributed pixels

Approved labels (local) contain 73 accept selections and the three explicit written approvals for Hasan0078, Hasan0176 and Hasan0253. Original reviewed shapes are the only approved foreground contributions. For Rifat0437, Hasan0085, Hasan0092 and Hasan0290 the additional marks requested by the reviewer stay outside supervision. Any new drafts in this round are excluded. The possible repeated view pair Hasan0074 and Hasan0078 each receives half the usual weight.

The 76 approved partial labels are combined with the earlier 71 blast and 93 brown-spot photos. In the partial cases only the approved interior and prior reviewed clear patches contribute to the direct loss. Clear patches are obtained by subtracting the former mark from the former validity mask. For Rifat these are restored to the 1,000-square coordinate canvas and mapped back to the full photo. The script checks for overlaps and verifies image and mask hashes. The remainder of each partial photo is unknown. This leaves supervision sparse near many boundaries. The model cannot infer disease identity from these labels with certainty.

## Controls

- Each run starts independently from the inherited run02 checkpoint with its SHA-256 checked. The code uses the same order of 240 unique photo IDs and no prior All95 weights. The four complete passes use 30 batches of eight each. No photo repeats inside a pass. This establishes case coverage, not the number of independent plants.
- Inputs are bicubic square resizes and targets are nearest-neighbour masks. Both branches use identical seeded quarter rotations, flips and colour jitter. The only configured change between runs is the input side. Resampling a compact preview adds no optical detail.
- Both encoder and decoder receive gradients. The code disables stochastic depth and dropout in the encoder. It uses the Pyramid decoder in training mode with dropout. The loader restores run02, then uses seed 123. The learning rate starts at 0.00004 for the encoder and 0.0005 for the decoder with cosine decay to 0.000002, weight decay 0.01 and gradient norm clipping at 5.
- Dense blast supervision uses binary cross-entropy with foreground weight 3 plus per-image soft Dice. The competing brown-spot loss applies only at marked brown pixels with coefficient 0.12. The approved partial loss applies per-photo binary cross-entropy separately averaged on reviewed positive and negative pixels, weighted by 0.025. This avoids letting large approved marks dominate that term.
- Only the 30 development cases are used to select the epoch and probability threshold. Each full epoch is eligible. The score is pooled blast IoU minus half the marked brown overlap on the legacy 128-square grid, over cutoffs 0.10 through 0.95 in 0.05 increments. The script loads the selected weights again, reproduces the score and checks that an encoder query matrix changed at every stage. The separate benchmark does not enter this training script.

## Files

[Training script](reviewed.py) · [Audit script](verify_runs.py) · 256 input records (local) · 512 input records (local) · 256 update order (local) · 512 update order (local)

The settings and locked files in each run record configuration, epoch, threshold and checkpoint digest. The exposure logs describe the complete four-pass run. For the selected weights, stop reading the log at the locked epoch.

The code relies on the existing project Python environment. The import path includes RicePilot/Training, RicePilot/Training/.deps and Outputs/06_Code. Input archives, run02 and the reviewed masks need to remain in place. The script takes the side lengths 256 and 512 as command-line arguments and refuses to overwrite either run folder. Use reviewed.maps for the larger input because the old fixed-size mapper asserts a 256-square shape. Training runs locally on CPU with six PyTorch threads.

