# Independent challenge audit

**Neither objective improved over joint_veto.** Both retained every prior blast alert and strict reference match. Healthy alerts stayed at 108/420. Tiny added one unmatched region on PS77. Leaf made no evaluation interventions. The [locked acceptance criteria](../Benchmark/protocol.md) failed.

## Alert decisions

[Independent replay](verify.py) checked all 970 paired decisions against the archived native controls, replayed Leaf on every alert and checked the frozen implementation hashes. The per-image results (local) show no lost or gained IDs. Rifat retained 451/474 blast flags. The masked set retained 28/30 blast and 1/18 brown spot flags. The secondary archive retained all 17 blast and three of 11 healthy flags. Tiny only adds to existing alerts. Its image-only shortcut leaves alert decisions unchanged.

Leaf tests whether replacing exterior background with adjacent paper removes A evidence. Unlike the earlier warmth veto, this requires a traced blade and backdrop edge. Of 451 positive Rifat blast photos, 306 lacked paired margins, 139 more lacked the required backdrop edge and six had mixed or interior evidence. Among 108 healthy alerts the corresponding counts were 64, 39 and four, with one more protected by pigmentation. **No evaluation alert reached the replacement test.** The development log (local) records one eligible healthy veto, index 355, and zero eligible blast examples. Zero observed losses do not establish safety when the veto activates.

## Localization

Rescoring (local) verified all 48 pairs at both grids across all four arms, using archived masks and maximum-sum one-to-one IoU at a 0.50 credit threshold. No target swapped. Small includes tiny.

| Grid | Tiny | Small | Larger | Unmatched before and after |
|---|---:|---:|---:|---:|
| 128 | 7/52 | 39/116 | 41/104 | 121 to 121 |
| 512 | 6/67 | 33/133 | 40/106 | 142 to 143 |

Tiny uses local A peaks and color contours at two image resolutions. Earlier joint proposals used tiled and learned probability regions. Both still require prior alerts. The two resizes share one photo. Ten blast photos qualified. The sole new component (local) surrounds a visible pale mark on PS77. All 90 added pixels fell outside the supplied annotation. This exceeded the 64-pixel tiny cutoff and did not project to 128. The mask mismatch cannot establish a diagnosis. At 512 pooled IoU fell from 32.0676% to 32.0617% and boundary F1 from 46.9566% to 46.9253%. Splits and merges stayed at 19 and eight.

PS77 and PS78 account for 55/67 tiny 512 references. The 61 missed tiny IDs comprise 1,418 labeled pixels, 1,309 uncovered. [Tracing the frozen rule](trace.py) gives cumulative upper bounds on recoverable misses. Of 56 on eligible photos, 52 were large enough for a minimum 12-pixel prediction to attain 0.50 IoU. Of those, 48 had at least half their area outside the exclusion band, 15 touched a selected search window, and three touched an allowed coarse contour. None became a strict hit. Only 14 of 56 had A at least 0.50 on the target itself. Per-target evidence (local)

The supplied development code uses fit and development rows. Neither inference function consumes IDs or labels. No evaluation fitting is evident in the inspected code. Calibration was narrow and the benchmark repeatedly reused. The [Tiny development notes](../Tiny/README.md) identify only two photos contributing native tiny development targets, both seen earlier by A. Run verify.py then trace.py with the existing project environment to reproduce these checks. No model, threshold or prior result was changed.
