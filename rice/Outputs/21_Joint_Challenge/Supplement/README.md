# Two additional tests | Stable detections and tiled views

**The tiled detector recovered two native tiny lesions on a single photo. It also added two unmatched regions.** Rechecking the original detections at shifted scales removed no false alert. Neither the user objectives nor the engineering acceptance checks (local) passed. These exploratory results are separate from the [primary study](../README.md). No changes to the default.

All 108 healthy-label alerts (local) · New matches and errors (local) · Compare all masks (local) · [Independent verification](Audit.md) · [Optional local predictor](../Trial/README.md)

## Photo alerts

All four methods kept exactly the same 108/420 healthy and 451/474 blast flags in the Rifat screening cohort. All 28/30 blast and 1/18 brown spot alerts in the mask cohort also survived. After recording the decision (local), the same check on the grouped Zenodo sample (local) found unchanged alerts on 3/11 healthy and 17/17 blast photos. These cohorts were used in previous studies.

[Persistence](../Persistence/README.md) runs the same model on two shifted views at 494 and 471 pixels, padding back to 512. The alert survives if any original high-response location repeats within three pixels at probability 0.90 in either view. Every alert met that rule. The figures below are medians across photographs of the share of original high-response pixels that repeated.

| Group | Alerts | Either view | Both views | Median peak | Lowest peak |
|---|---:|---:|---:|---:|---:|
| Healthy | 108 | 99.92% | 96.60% | 0.99981 | 0.9473 |
| Blast | 451 | 100% | 98.91% | 0.99998 | 0.9604 |

Even Healthy0445 (local), the only alert with no location repeated in both views, retained 38.86% of its core in one view and reached 0.9797. The illustrated response follows the blade edge. Stable responses can arise from a real feature on a healthy leaf. The screen has image labels only. A label cannot establish the identity of a specific mark.

Per-photo repeat evidence (local) · Group statistics (local) · Support distributions (local)

## Lesion masks

[Tile](../Tile/README.md) checks local signal on overlapping patches at 1024 and 1152 pixels after rotating the second image a quarter turn. The detector aligns both views and keeps compact islands with repeatable shape, position, confidence and local contrast. It can add at most three isolated components per grid on an existing alert. It cannot alter photo sensitivity or false alerts. In the combined arm, a Persistence veto takes precedence.

| Grid and method | Tiny | Small | All matches | Unmatched | Splits / merges | Singletons | IoU | Boundary F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 128 joint_veto or Persistence | 7/52 | 39/116 | 80/220 | 121 | 19 / 6 | 3 | 30.959% | 53.001% |
| 128 Tile or both | 8/52 | 40/116 | 81/220 | 122 | 19 / 6 | 4 | 30.964% | 53.017% |
| 512 joint_veto or Persistence | 6/67 | 33/133 | 73/239 | 142 | 19 / 8 | 0 | 32.068% | 46.957% |
| 512 Tile or both | 8/67 | 35/133 | 75/239 | 144 | 19 / 8 | 0 | 32.085% | 47.135% |

All previous matched identities and mask pixels survived on both grids. Small includes tiny. Larger matches remained at 41/104 and 40/106. Scores pool 30 blast masks under the [primary definitions](../Benchmark/protocol.md). Grids have different references and the gains cannot be summed across them.

- New matches (local) were PS78 region 1 at 128, and PS78 regions 1 and 29 at 512. Native ground-truth areas were 23 and 44 pixels. At 128 one of two added components matched, with two of three added pixels in the reference.
- New native regions (local) included two strict matches out of four. One 23-pixel PS78 prediction fell entirely outside the supplied annotation. On PS77, 38 of 40 new pixels overlapped the 76-pixel reference region 15, giving IoU 38/78 = 0.487. That narrowly missed the 0.50 cutoff. In total 97 of 140 added pixels were inside and 43 outside.
- Tiny-sized prediction precision against any strict reference increased from 6/29 to 7/31 at 128 and from 6/34 to 8/38 at 512. The increases coexist with more unmatched predictions.
- Three mask photos met the 896-pixel minimum short side and prior-alert requirement. PS77 and PS78 changed, RB11 did not. They accounted for 61/67 native tiny references. The single frame supplying the gains, PS78, alone carries 41/67. This is insufficient evidence for transfer to other plants or cameras. Threshold development had only five fully labeled high-resolution photos and used an earlier joint baseline. Current scores use the full joint_veto and strict one-to-one assignment.

Eligible frames and proposal stages (local) · Gained and lost IDs (local) · Target retention (local) · Predicted components (local) · Precision (local) · Full metrics (local)

## Reproduction

The [supplementary plan](protocol.md) preceded scoring. Each implementation was hash-locked and scored without subsequent threshold fitting. Use `& .\21_Joint_Challenge\Supplement\run.ps1` from Outputs after the primary evaluation. The [runner](run.ps1) uses the verified native controls and cached first tile grid. It generates both shifted views, the second tile grid on eligible masked frames, and the galleries. Tile has no effect on photo decisions by construction, so the unmasked screen and archive need no Tile segmentation run. The [trial command](../Trial/predict.ps1) keeps experiments separate from the operational path.
