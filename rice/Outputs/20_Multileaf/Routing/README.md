# Frozen RGB scene router

The frozen SHA-256 for `route.py` is `d972bad124248a0ab45e24f4af066a12b99f0513e0ee91ede0e5ea5f737f3fdd`.

Call `use(im)` once per full, EXIF-corrected PIL RGB photograph. True selects the optional multileaf verifier. False retains the existing path. No default changed. This heuristic uses only RGB pixels. It requires NumPy and Pillow, with no checkpoint or mutable inference state.

The rule resizes the full frame to 192 × 192. A pale background needs separated green runs across many scanlines. Field photographs need distributed directional edges in vegetation. The field route accepts repeated parallel light and dark transitions or a dense stand with sufficient contrast, consistent central color and no broad smooth central strip.

Thresholds were selected by inspecting fit composition examples and statistics. The fit and development subsets come from the intersection of the multiscale roster with the composition audit. The 15 additional train healthy photographs were visible during design and have no individual composition scores here. No held photographs or previous scores were used. Development was checked after freezing, with no retuning.

| Composition audit | Multiple routed | Other routed |
| --- | ---: | ---: |
| Fit, all | 165 / 182 | 1 / 257 |
| Fit, healthy | 158 / 161 | 0 / 21 |
| Fit, blast mask | 7 / 12 | 1 / 57 |
| Fit, brown spot mask | 0 / 3 | 0 / 90 |
| Fit, partial annotation | 0 / 6 | 0 / 89 |
| Development, all | 29 / 32 | 0 / 6 |
| Development, healthy | 28 / 30 | 0 / 6 |
| Development, blast mask | 1 / 2 | 0 / 0 |

Other includes single, dominant with vegetation and uncertain. The additional healthy train set activated 15 / 15. Fit multiple results are dominated by 148 plain-background healthy photographs. Only 17 / 34 remaining multiple scenes routed. The rule can miss mixed, sparse or low-contrast groups and can accept a prominent foreground blade in dense vegetation. Counts describe composition only. They do not measure disease detection.

## Repeat the check

From the project root in PowerShell, run

```powershell
& "PostTraining/.venv/Scripts/python.exe" -B -c "import sys,runpy;sys.path[:0]=['RicePilot/Training/.deps','Outputs/20_Multileaf/Routing'];runpy.run_path('Outputs/20_Multileaf/Routing/check.py',run_name='__main__')"
```

The check uses the historical audit copies and the additional train healthy images. Four threads were tested.
