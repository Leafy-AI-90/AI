# Optional rice-leaf predictor

These three research modes leave **A filtered** as the project default. Run from the Leafy AI project root using the existing local environment and model files.

```powershell
$predictor = ".\Outputs\15_Boundaries\Independent\predict.ps1"
& $predictor -Image ".\leaf.jpg" -Output ".\combined.png" -Mode combined
& $predictor -Image ".\leaf.jpg" -Output ".\suppress.png" -Mode suppress
& $predictor -Image ".\leaf.jpg" -Output ".\spatial.png" -Mode spatial
```

Each output must be a new PNG path. Default output is a 512 × 512 binary mask. Use `-Grid 128` for the historical grid. Native decoding honors EXIF orientation. Use `-Decode screen` only to reproduce the draft JPEG screen. JSON reports the mode, output area, any veto, original and final alerts, and largest connected area at 128. An alert requires eight connected pixels at 128 even for a 512 mask.

| Mode | Behavior |
|---|---|
| suppress | Retain the incumbent mask unless the independent veto clears the frame on both grids. |
| spatial | Refine the incumbent mask without the veto. |
| combined | Apply spatial refinement and clear the frame if the veto fires. |

**Known tradeoff.** In the reused comparison, combined raised small matches from 27 to 34 at 128 and 23 to 26 at 512. New merges lost one earlier match at 128 and two at 512. Suppress preserved the prior masks on all 48 labelled pairs. Both veto-enabled modes reduced healthy alerts from 115 to 113 and kept the 452 prior blast alerts. Comparison (local) · Changed targets (local)

## Live checks

All 30 mode and grid comparisons (local) agreed pixel-for-pixel. RB13, BLAST2_031 and PS79 matched saved benchmark masks, including both gains and merges. Healthy0058 and Healthy0238 matched replay of cached probabilities on both grids and the archived screen counts at 128. The screen has no archived 512 mask. The unchanged default still flagged Healthy0058. The opt-in veto cleared both cases.

To repeat the checks with the project archive and scored files available, run the following from the same project root. This refreshes only the PNG comparisons and CSV under Independent/Checks.

```powershell
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
& ".\PostTraining\.venv\Scripts\python.exe" ".\Outputs\15_Boundaries\Independent\check_predictor.py"
```
