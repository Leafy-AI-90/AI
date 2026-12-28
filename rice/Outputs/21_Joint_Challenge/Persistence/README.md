# Localization persistence

This experiment operates only after a Joint_veto alert. It neither updates the model nor changes a retained segmentation. A veto clears the photo alert and both masks. No source, file name, image dimensions or annotation enters the classifier.

## Frozen decision

Run two more A views in one batch per photograph. Resize the full RGB photograph bicubically to 494 and 471 pixels square. Reflect-pad to 512, placing the resized top-left corners at (row 5, column 13) and (row 29, column 11). The two scales and offsets alter the sampling grid while keeping all original content visible.

Use every pixel of the original A map at or above 0.90, including isolated and previously filtered evidence. For each coordinate i and view size n, project the center with floor((i + 0.5) × n / 512). Find the strongest response within three pixels along each axis in the resized content, excluding padding. **Keep the alert when at least one location repeats at or above 0.90 in either view.** Suppress only when all locations fail in both views. Empty, malformed map shapes or nonfinite evidence keep the alert.

The score is the strongest matched response over locations and views. The repeat_fraction and both_fraction columns are the shares of original core pixels reaching 0.90 in at least one or in both views, respectively. These fractions describe localization stability. They do not control the veto.

## Fit and development

The alert roster comes from the 191 rows in ../Leaf/audit.csv, matched by training roster index, role and class. All 191 had usable evidence. Of the 176 positive alerts, 83 were Blast and 93 were approved training positives. All were retained. All 9 healthy and 6 brown spot alerts were also retained. Hence there was no reduction in false alarms on these inputs. Many positives were already used in training, and only 15 negatives reached this stage.

Before freezing, we checked support in one versus both views and the first, 16th and 64th strongest matched core responses. The six descriptive order statistics remain in development.csv. Even the weakest positive's best two-view match was 0.9836. The lowest negative two-view match was 0.9673. Choosing a stricter cutoff in this gap would rely on one development brown spot. We retained the model's existing 0.90 cutoff and let any one repeat protect an alert. Only this one rule was sent for evaluation.

Split | Type | n | Veto | Min peak | Median either | Median both
---|---|---:|---:|---:|---:|---:
fit | Blast | 68 | 0 | 0.990164 | 99.98% | 99.60%
fit | approved | 93 | 0 | 0.991765 | 99.98% | 98.74%
fit | Healthy | 7 | 0 | 0.999141 | 100.00% | 98.33%
fit | Brownspot | 4 | 0 | 0.993791 | 99.97% | 97.24%
dev | Blast | 15 | 0 | 0.998405 | 100.00% | 99.22%
dev | Healthy | 2 | 0 | 0.998935 | 99.53% | 85.54%
dev | Brownspot | 2 | 0 | 0.981880 | 99.35% | 86.29%

Each median summarizes per-image fractions. Min peak is the smallest score in that group. A complete initial run took 43 seconds after imports with four CPU threads. Timing varies with concurrent workloads.

## Reproduction

The runtime hash was sent before evaluation. It uses tiles.a_model(), which verifies A against its own lock. The separate evaluation harness owns held-out scoring. No evaluation reports or outcomes were used here.

```powershell
$env:PYTHONPATH="RicePilot/Training;RicePilot/Training/.deps;Outputs/17_Multiscale/Fusion"
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="4"
$dir="Outputs/21_Joint_Challenge/Persistence"
PostTraining/.venv/Scripts/python.exe -B "$dir/develop.py"
PostTraining/.venv/Scripts/python.exe -B "$dir/verify.py"
PostTraining/.venv/Scripts/python.exe -B "$dir/summary.py"
```

verify.py checks synthetic alignment at edges, exact threshold behavior, distant distractions, multiple foci, invalid evidence and agreement of batch and single-image calls. summary.py verifies the runtime hash, roster identity and fraction consistency before printing the table.
