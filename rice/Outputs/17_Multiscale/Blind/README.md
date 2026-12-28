# Optional research mode · joint_veto

**108 healthy alerts out of 420, with all 451 previous blast-photo alerts retained.** The extra veto removed three alerts beyond joint and combined, a reduction of 0.71 percentage points on this screen. Against A_filtered it removed six, or 1.43 percentage points. It changed no pixel on the 48 mask pairs. They are a separate dataset from the 894 photo labels.

Review the three removed alerts (local) · Review all paired masks (local) · [Full supplemental benchmark](Benchmark/README.md) · [Original study](../README.md)

| Native decode | Healthy / 420 | Blast / 474 | Small 128 / 116 | Tiny 128 / 52 | Small 512 / 133 | Tiny 512 / 67 | Larger 512 / 106 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 114 | 451 | 27 | 2 | 23 | 2 | 40 |
| Combined | 111 | 451 | 34 | 3 | 26 | 2 | 42 |
| Joint | 111 | 451 | 39 | 7 | 33 | 6 | 40 |
| Joint with extra veto | 108 | 451 | 39 | 7 | 33 | 6 | 40 |

This exploratory rule cleared the numerical goal for healthy alerts, blast-photo retention and small-target improvement. It still fails the original engineering criteria. The 512 prediction has 142 unmatched components and 19 splits versus 127 and 16 for combined. It loses the same two larger matches, BLAST2_031 #12 and PS76 #4. The earlier joint study was already complete when the extra rule was proposed. The [selected default](../selected.json) stays A_filtered.

## Run the optional mode

From the Leafy AI project root, supply an existing image and a new PNG path in an existing directory.

~~~powershell
.\Outputs\17_Multiscale\Blind\predict.ps1 -Mode joint_veto -Image ".\leaf.jpg" -Output ".\research-mask.png"
~~~

The [research command](predict.ps1) uses full RGB decoding with EXIF orientation. It saves a square 512-pixel binary mask by default. Add `-Grid 128` for the decision grid. The JSON gives the original joint alert, the final alert, any veto reason and foreground pixel count. The regular [predictor](../Training/predict.ps1) is unchanged.

## Why those three changed

The [frozen rule](veto.py) runs only on a joint-positive photo with 1–1,024 raw A pixels at or above 0.90 on the 512 grid. It checks red minus green after local averaging and the previously trained 256 context network. A veto clears the whole prediction at both grids. Otherwise it returns the exact joint mask.

- **Healthy0116** met the green rule. The core was strongly green-dominant and the broader area lacked a warm-colored patch.
- **Healthy0191 and Healthy0228** met the unsupported rule. The 256 model gave weak evidence even at the best nearby aligned location. The core had little warm color and no strong surrounding warm patch protected the alert.

The rule does not settle whether any given mark is disease. A real lesion without warm color or with poor contextual support could be suppressed. All gain here consists of three photo labels on a repeatedly used screen. The separate healthy sample remained at 2/23 flags.

## Verification

[Independent audit](Audit.md) confirmed the three removals, exact blast identities and 96 unchanged masks. Live checks (local) found zero differing pixels in both output sizes on Healthy0116, Healthy0191, Healthy0228, Rifat0002, Rifat0003, Rifat0004, PS77, PS78, PS76, RB13 and BLAST2_031. The six screen photos use replayed probabilities as a control. The five paired cases use saved binary masks. Command smoke test (local) · Rule lock (local) · Every screen photo (local) · Every mask-pair decision (local) · Identity checks (local) · External check (local) · [Inference implementation](Benchmark/live_extra.py)
