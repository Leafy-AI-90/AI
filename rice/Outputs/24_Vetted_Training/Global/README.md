# Global photo verifier — rejected

The frozen candidate cleared 3 of 11 reserved unanimous false alerts, but removed 6 prior screen Blast alerts (451 to 445 out of 474) and 7 of 70 mixed or possible alerts (2 mixed and 5 reject_fp). These losses fail the predeclared retention criteria in locked.json. Keep joint_veto as the reference. No revisions were fit to these outcomes.

Benchmark and archive photo counts were unchanged. Lesion matches stayed at 80/220 on the 128 grid and 73/239 on the 512 grid. Neither grid lost a prior match in any size band. See summary.csv, retention.csv and changes.csv. These sets have different coverage and cannot substitute for the screen audit.

## Training

A nonnegative logistic regression combines 16 photo-level measurements of pigmentation, tissue surrounding warm patches, variation across the blade, and aligned A and context probabilities across the whole frame. These include weak evidence outside the most confident A sites. Global guards retain photos with strong color or detector evidence or insufficient green tissue. Scores are ranking values, not calibrated disease probabilities. Each region inherits its photo score.

Only the 26 Split/train.csv photos contributed new negatives. All 164 designated Blast or approved fit originals were prepared from native RGB, with 161 producing an active proposal. Five grouped folds provided out-of-fold estimates. The locked cutoff 0.02 is below 80% of the minimum positive fit or held-fold score, even counting guarded examples. It cleared 5/26 fit negatives with no training positive losses. These positives include photos seen by prior models. Their score floor did not generalize.

## Reproduction

From this folder run `./infer.ps1 -Image input.jpg -Output fresh.png -Grid 128` for research inference. A 512 grid is also supported. This launcher supplies the torch import missing from the original locked prediction CLI. It leaves the scorer and hashes unchanged.

In a fresh sibling folder containing the original scripts only, run `./run.ps1 prepare`, `./run.ps1 fit_global`, then `./run.ps1 score` with the project environment, original inputs, cached maps and Rice_handoff.zip available. The 175 MB fit.npz is a regenerable intermediate. The trained weights are in model.npz. The original lock and paired score are preserved in locked.json and scored.json.
