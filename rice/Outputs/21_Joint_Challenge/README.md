# Rice blast | Joint detection challenge

**The combined test failed.** Healthy alerts stayed at 108/420. All 451 of 474 previous blast alerts survived. Tiny lesion matches stayed at 7/52 and 6/67. The sole new prediction fell outside the annotation. The research comparison is [Round 17 joint_veto](../17_Multiscale/README.md). The operational default remains unchanged.

Review masks (local) · Inspect the extra region (local) · Inspect Leaf decisions (local) · [Independent audit](Audit/README.md)

## Supplementary result

[Two further tests](Supplement/README.md) recovered two native tiny matches on PS78 while adding two unmatched regions. Every healthy alert persisted. Inspect all 108 healthy alerts (local) · Review additions (local) · [Trial commands](Trial/README.md)

## Paired scores

The screen comprises 894 Rifat photos with image labels. The segmentation cohort comprises 30 blast and 18 brown spot photos. A photo can alert despite missing the annotated lesion. All arms flagged 28/30 blast and 1/18 brown spot images in that cohort. No alert changed on either cohort.

| Arm | Healthy alerts | Blast alerts | Tiny 128 | Tiny 512 | Small 128 | Small 512 | Unmatched 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| joint_veto | 108 | 451 | 7 | 6 | 39 | 33 | 142 |
| Leaf | 108 | 451 | 7 | 6 | 39 | 33 | 142 |
| Tiny | 108 | 451 | 7 | 6 | 39 | 33 | 143 |
| Both, primary | 108 | 451 | 7 | 6 | 39 | 33 | 143 |

Small includes tiny, with 116 and 133 reference regions. Larger matches stayed at 41/104 and 40/106. No reference identity was lost or gained in any size band. Splits and merges were 19 and 6 at 128, 19 and 8 at 512. Native singletons stayed at zero. At 128 all prediction pixels were unchanged. At 512 the combined arm added a single 90-pixel region on PS77. All 90 pixels were outside the label. The visible pale mark cannot be classified from this mismatch. Pooled IoU fell from 32.0676% to 32.0617% and boundary F1 from 46.9566% to 46.9253%.

Only 6 of 29 tiny-sized predictions matched any reference at 128, including five tiny references. At 512 the counts were 6 of 34 and four. Larger predictions can match tiny references, so predicted-size precision and reference-size detection count different sets. Eight and 15 tiny predictions respectively had zero overlap. These results are on blast-labeled masks only.

Photo decisions (local) · Mask metrics (local) · Component precision (local) · Reference identities (local) · Gains and losses (local) · Acceptance checks (local)

## Why the attempts stalled

[Leaf](Leaf/README.md) checks whether an apparent lesion depends on the outside edge of a photographed background. Only geometrically safe cases get a second prediction with that strip replaced by adjacent neutral paper. **None of 559 alerts qualified for replacement.** This test supplies no evidence about how the second prediction would perform on the Rifat screen.

| First stopping rule | Healthy | Blast |
|---|---:|---:|
| No paired blade margins | 64 | 306 |
| No sustained backdrop edge | 39 | 139 |
| Mixed or interior evidence | 4 | 6 |
| Pigmented support | 1 | 0 |

[Tiny](Tiny/README.md) searches around existing model peaks for an isolated color contour that remains stable across two resizes. Only already alerting photographs with three or more prior 8–128 pixel components qualify. The development replay (local) gained two tiny matches per grid. Its 11 native tiny targets came from two photos both seen by the earlier model, and development influenced the thresholds. Transfer was uncertain.

- Ten blast frames qualified in evaluation. Of 246 selected peaks, 11 fell near borders, 227 failed the first contour check, one failed the finer contour, three failed signal or shape checks, three failed stability and one passed.
- Of 61 missed native tiny targets, 56 were on qualifying frames. For 42 of those 56, no full-frame A response reached 0.50 within three pixels of the target. The independent trace (local) found only 15 still feasible at the search-window step, then three touching a permitted coarse contour. None were recovered.
- The historic **2× tiled probability map** carries different evidence from resampling the RGB photo. On its own it matched 10 native tiny targets, four shared with joint_veto. Five of the six additional hits fell beyond the frozen three-component budget per image. One touched an exclusion band. It also missed two existing hits. At 128 the corresponding raw counts were nine hits, five additional and three lost, with four additional hits beyond the four-component budget and one too close. This diagnostic traces gates and does not establish that releasing them would improve precision.
- Every additional raw tiny hit was on PS77 or PS78. Those two images hold 38/52 tiny references at 128 and 55/67 at 512. The same benchmark has been used repeatedly. These are paired observations, with little evidence for transfer to other photos.

Leaf stops (local) · Tiny eligibility (local) · Peak stops (local) · Tiny target trace (local) · Source and image counts (local)

## Verification and reproduction

The [locked plan](Benchmark/protocol.md) required fewer healthy alerts, retention of all prior blast alerts and small reference IDs, and more tiny hits on each grid. Broader engineering checks also reject new unmatched components or weaker boundary and overlap scores. Each method was frozen before its scoring. The decision record (local) precedes the 28-photo Zenodo check (local). Every arm retained exactly the same 3/11 healthy and 17/17 blast alerts there. These groups are small, previously used and lack lesion outlines.

The replay verified native EXIF-corrected RGB bytes, probability caches, all control flags and prediction pixels at both grids. An alert requires an eight-connected 128-grid component of at least eight pixels. Leaf may clear both grids. Tiny preserves all prior pixels and only acts on active photos, so its image-level flags follow directly without localization inference on unmasked photos. The combined arm applies Leaf's veto to both outputs.

Masks use eight-connectivity and one-to-one pairing by maximum summed IoU, crediting pairs at IoU of 0.50 or above. Tiny is at most 4/64 pixels and small is under 32/512, respectively. Boundary F1 uses a Euclidean tolerance of 1 pixel at 128 and 4 pixels at 512.

From the Outputs directory, run `& .\21_Joint_Challenge\Benchmark\run.ps1` with the existing virtual environment and prior caches. The [runner](Benchmark/run.ps1) regenerates this evaluation and review files. It neither trains weights nor changes the earlier selection.
