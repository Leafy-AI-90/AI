# Experimental photo verification

**Opt-in research candidate.** The two-stage check reduced the historical screen to 82 healthy-labelled alerts and kept 451 blast-labelled alerts. It was selected after earlier results were known. Three grouped refits (local) did not reproduce that gain reliably. The operational model stays unchanged.

### Run on one local image

From the Leafy AI project folder in PowerShell, use a new output path. The mask is optional.

```powershell
.\Outputs\32_Review_Trial\predict.ps1 -Photo '.\Outputs\02_Sources\JournalData\Rifat\Healthy\HL_313.jpg' -Mask '.\review_313.png'
```

The script uses the existing project Python environment and neighbouring model files. Moving this folder alone will break dependencies. It returns the original Joint_veto flag and the final alert. A skipped check has a null score. Scores are internal support measurements, not disease probabilities. A suppressed photo returns an empty mask. Accepted predictions retain the Joint_veto 512-grid mask. This script does not run the separate experimental dense overlay.

[Launcher](predict.ps1) · [Predictor](candidate32.py) · Model hashes (local) · Direct image checks (local)

## Exact rule

1. Run the original native RGB Joint_veto model. Leave quiet photos quiet.
2. For an alert, calculate colour, morphology, leaf-margin and cross-resolution evidence. All six estimates from three tree and logistic fits must fall below 0.30 to continue to suppression.
3. Evaluate the original-resolution pixel classifier inside each original trigger. Use the 90th percentile of up to 384 sampled pixel scores per component. Suppress only if every component scores below the saved threshold of approximately 0.294724.
4. Otherwise keep the exact original alert and mask. The inference function has no access to review decisions or image IDs as features.

The rule was examined after observing complementary errors in the trained models. The original paired-filter primary experiment tied Joint_veto, with 108 healthy and 451 blast flags. [Independent check](../33_Pair_Trial/Spatial/External/README.md)

## Files

- [Preparation](prepare.py) reconstructs the native screen. The review-only mode builds the smaller set used by the regional experiments.
- [Fixed model](fixed.py) excludes all screen blast photos from fitting. [Context study](context_gate.py) also tests a separate exploratory cross-fitted model with weak screen labels. That diagnostic is not used for single-photo prediction.
- [Combined audit](combine.py) checks the original paired and whole-photo decisions and [external.py](external.py) reconstructs the additional controls.
- [Follow-up](followup.py) adds the nine approved blast photos at photo level. The saved models were rebuilt from these same inputs and verified against the recorded scores before the direct image test (local).
- [Five-fold refit](nested.py) and [repeats](repeat.py) refit both branches without access to each scored group. Inner folds set both cutoffs. Group reports include all 894 photos. The primary detector is fixed across runs.
- [Final comparison](../34_Benchmark/README.md) lists the limitations, training populations and benchmark results. The scripts are a record of this run. New experiments should have separate output directories to preserve locks.

