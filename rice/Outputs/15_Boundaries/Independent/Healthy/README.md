# Independent healthy alert veto

This experiment scores local candidate texture and support from frozen A. It never adds lesions or edits individual boundaries. A True decision removes an entire A_filtered alert on both grids. Otherwise all existing predictions stand.

Call `veto(im, a, c, new=None, base=base128)` from `veto.py` with an RGB PIL image, the 512 A map, 256 context and a boolean A_filtered mask at 128. Context is used only to construct the base mask when omitted. B is accepted for compatibility and unused. Inference needs NumPy, SciPy and Pillow. The loader checks the SHA-256 of the array-only forest against `manifest.json`.

## Method

The existing mask must have an eight-connected component of at least 8 pixels. On A projected to 128 at 0.90, the largest component must be under 48 pixels, total area at most 64 and peak below 0.999. All A components of two or more pixels plus singletons reaching 0.95 get scored, including any dropped by earlier filters. One component scoring at least 0.35 protects the entire photo. Failure to obtain valid local features also protects the photo.

Each region is compared with its surrounding ring in pooled RGB at 256. Features include local opponent and luminance distribution differences, high-frequency residual ratios, structure tensor energy and directional coherence changes, and A support inside and just outside the region. There are no source, frame-location, name or ID features. Five sets of 80 shallow randomized trees yield a mean positive vote. The vote is a ranking score and carries no calibrated probability interpretation.

## Data and checks

The 477-photo training roster contains 166 positive, 218 healthy and 93 Brownspot photos. Brownspot contributes no fit samples. Positive regions must touch a mark and healthy regions serve as hard negatives. Fit uses 315 positive and 133 healthy regions. Inverse square-root region counts limit dominance by a single photo. Five folds preserve original groups where recorded, and otherwise split by photo. The A teacher is fixed and has seen training data. Only the veto is cross-fitted. Train-only cutoff selection included checking a preliminary setting and adding protection for strong singletons. The grouped figures are design checks, not independent validation.

The locked veto retains all 163 raw positive training alerts and 13 raw development Blast alerts. Only 15 positive training alerts and zero development positives passed the eligibility limits. Of 45 raw healthy training alerts, 15 score below cutoff out of fold and 23 under the combined forest. These numbers precede the existing filter, so they do not measure incremental benefit over A_filtered. A live PIL replay of all 38 eligible healthy training photos reproduced 23 decisions with the raw A mask as base. An empty base never triggered. The 30 development photos contributed no training samples.

## Reproduction

Use the project PostTraining Python environment. Run `fit.py` with the directory structure preserved in a fresh sibling of this folder containing only the two Python files. The script checks the existing training roster, teacher hashes and development split. Run `fit.py --lock` in the fresh copy to export weights and a manifest. It refuses to overwrite an existing lock. No labels are read during inference.
