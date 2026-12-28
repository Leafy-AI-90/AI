# Optional Joint_veto trial

Research only. The existing selection and predictors stay unchanged. From the Leafy AI project root, provide a local image and an unused PNG path in an existing directory.

~~~powershell
.\Outputs\21_Joint_Challenge\Trial\predict.ps1 -Image '.\leaf.jpg' -Output '.\mask.png' -Mode tile -Grid 512
~~~

| Required mode | Operation |
|---|---|
| baseline | Reproduce Joint_veto |
| tile | Add isolated regions supported by two high-resolution views |
| persistence | Clear both grids only when no original focus repeats in either shifted view |
| both | Apply persistence first. A veto overrides all additions |

[PowerShell launcher](predict.ps1) · [Python predictor](trial21.py) · [Trial plan](../Supplement/protocol.md)

Full RGB decoding honors EXIF orientation. Choose grid 128 or 512 for the binary square PNG. The JSON alert always uses eight connected pixels with diagonals on the 128 grid. Both optional modules require a prior Joint_veto alert. Tile skips short sides below 896 pixels. From 896 through 1,023 it computes its own 1,024 view. From 1,024 upward it reuses the baseline tiled view. It compares that view with a rotated 1,152 view. Only the local image and frozen models feed prediction.

[Native replay](verify21.py) matched all 24 archived masks (local) pixel for pixel across four modes, two grids and three original photos. PS78 changed at both sizes, PS77 only at 512, and RB11 stayed unchanged. On the full marked cohort (local), tile added two tiny matches at 512 and raised unmatched components from 142 to 144. Persistence changed no screen alert (local). These results do not establish a reduction in healthy false alarms.
