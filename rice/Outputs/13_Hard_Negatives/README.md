# Rice leaf imaging | Hard-negative mining

**Keep A_filtered.** The protected hard-negative rule preserved the 452 previously flagged blast photos and every previously matched small and tiny target. It also left all 115 healthy alerts in place. No tested configuration met the full release conditions.

Selected configuration (local) · [Run a prediction](Training/README.md) · 102-row comparison (local) · Current scores (local) · Paired differences (local)

## What changed

- **The primary rule tied the incumbent.** HN_verify retained 452/474 blast-labelled alerts (95.36%) and 115/420 healthy-labelled alerts (27.38%). No photo flag changed across 894 images. All 96 masks from the 48 pairs at two resolutions were pixel-identical to A_filtered. It matched 27/116 small references at 128 and 23/133 at 512. Both grids retained two tiny matches.
- **Using the trained network directly lost detections.** HN_filtered reduced healthy alerts from 115 to 96, a 4.52 percentage point drop. It also removed seven blast alerts. It lost four previous small matches at 128 and five at 512. A new 512 match brought its net native count to 19/133.
- **Additional epochs increased suppression.** At epoch eight, the filtered hard-negative network produced 83 healthy alerts but lost 17 previously detected blast IDs. At that same epoch, uniform negative training produced 118 healthy alerts and 454 blast alerts. Mining removed 35 healthy alerts and 19 blast alerts relative to that matched control.
- **Low small-lesion recall remains unresolved.** Exact preservation of two tiny matches at each resolution leaves 50/52 and 65/67 tiny references undetected. An image flag need not correspond to the marked symptom.

## Matched comparison

HN and control use the development-selected checkpoints from epochs 1 and 7, respectively. Both ran all eight epochs. HN8 and control8 are supplementary last-epoch diagnostics with no role in checkpoint or release selection. Lost columns count specific prior IDs relative to A_filtered. New detections cannot cancel losses. Native means the 512 output grid. IoU is pooled over the 30 blast-labelled mask pairs.

| Configuration | Healthy /420 | Blast /474 | Blast lost | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 128 | IoU 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| HN_verify | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control_verify | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| HN_filtered | 96 | 445 | 7 | 23 | 4 | 19 | 5 | 2, 1 | 135 | 0 | 29.08% | 29.97% |
| control_filtered | 118 | 454 | 0 | 27 | 2 | 23 | 0 | 2, 2 | 138 | 0 | 30.96% | 31.70% |
| HN8_filtered | 83 | 435 | 17 | 26 | 1 | 22 | 2 | 2, 2 | 127 | 0 | 29.51% | 30.17% |
| control8_filtered | 118 | 454 | 0 | 27 | 2 | 23 | 0 | 2, 2 | 138 | 0 | 30.95% | 31.69% |
| HN8_verify | 115 | 451 | 1 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control8_verify | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| verifier_components | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |

The matched control and hard-negative arm used identical image order, loss coefficients, seed, optimization schedule, lesion protection and frozen 512 encoder. At their respective selected checkpoints HN_filtered removed 22 healthy and nine blast alerts relative to control_filtered. Comparing epoch eight with epoch eight removes the difference in training duration. The separate component verifier on A_filtered produced no improvement. [Verifier evidence](Audit/README.md)

## Detection identities

HN_filtered lost the blast-labelled photo IDs Rifat0152, Rifat0182, Rifat0198, Rifat0316, Rifat0417, Rifat0418, Rifat0496. The lost 128 references were PS77 #2, RB11 #3 and #13, and RB13 #7. The five lost 512 references were PS77 #9, RB11 #6, and RB13 #3, #4 and #7. RB13 #3 was tiny. The new native hit was PS81 #6.

Every prior blast ID (local) · Every previously matched small ID (local) · Changed flags (local) · Lost and gained references (local) · Primary mask changes (local)

## How the networks were trained

Each continuation used 391 unique training photos per epoch. These were 71 fully supervised blast photos, 93 brown-spot competitors, 95 approved partial annotations and 132 reviewed healthy-labelled negatives. Each arm completed 264 optimizer updates and 3,128 image exposures. The existing SegFormer B0 encoder stayed frozen. PyTorch updated 26,896 parameters in the pyramid decoder using AdamW. The two training runs took 119.7 and 129.9 seconds.

Both arms gave equal weight to each marked component within the auxiliary positive loss. They penalized decreases on marked foreground where A had probability at least 0.90. Mining ranked negative pixels by the mean of A and current network confidence. It emphasized the top 1% within each healthy photo and within marked brown-spot regions. The control used uniform weighting. Retention was a soft penalty. It did not impose exact detection preservation during training.

Development used 30 photos and a fixed threshold of 0.90. The selection score was foreground IoU less half the brown-spot overlap and 0.1 times each of the two fractions lost from A, previously touched regions and previously flagged blast photos. A development region needed only one predicted pixel of overlap. The harder benchmark requires IoU of at least 0.50 for a one-to-one match. HN lost one of 57 prior development-region touches at every epoch. HN epoch 1 had development IoU 51.92% versus 52.91% for control epoch 7.

[Training protocol](Training/protocol.md) · Checkpoint and timing audit (local) · HN history (local) · Control history (local) · Mined pixels (local) · Training exposures (local) · Split checks (local)

## Operating rules

**Raw** thresholds each 512 model at 0.90. **Filtered** substitutes it into the established glare, context and debris pipeline. **Verify** starts with A_filtered. It suppresses a whole prediction only when the trained network has no eight-pixel alert, no support at 0.90 near A’s active pixels, and the 256 context has no local support at 0.85. The vicinity is a two-pixel dilation on the 128 grid. Context omits the local 512 requirement. Two_cue omits the context requirement. Both still require an absent trained-network alert. These alternatives are secondary.

| Configuration | Healthy /420 | Blast /474 | Blast lost | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 128 | IoU 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_raw | 136 | 456 | 0 | 27 | 0 | 20 | 3 | 2, 1 | 1140 | 932 | 30.80% | 30.62% |
| HN_raw | 113 | 446 | 7 | 23 | 4 | 18 | 7 | 2, 0 | 1000 | 806 | 29.09% | 28.93% |
| HN_context | 108 | 446 | 6 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| HN_two_cue | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control_raw | 137 | 457 | 0 | 27 | 2 | 21 | 2 | 2, 1 | 1045 | 836 | 30.97% | 30.79% |
| control_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control_two_cue | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| HN8_raw | 95 | 437 | 16 | 26 | 1 | 19 | 5 | 2, 1 | 954 | 774 | 29.52% | 29.23% |
| HN8_context | 100 | 440 | 12 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| HN8_two_cue | 114 | 451 | 1 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control8_raw | 137 | 457 | 0 | 27 | 2 | 21 | 2 | 2, 1 | 1041 | 834 | 30.96% | 30.78% |
| control8_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| control8_two_cue | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |

## Decision and scope

The [locked rule](Benchmark/protocol.md) required fewer than 115 healthy alerts, all 452 prior blast IDs, all small matches including tiny targets, no unmatched native single pixels and no more than 136 unmatched native components. The sole eligible primary was HN_verify. Neither the matched control nor any secondary configuration qualified. The screen uses eight connected predicted pixels on the 128 grid. Region assignment maximizes summed IoU with eight-neighbor connectivity. Small areas are under 32 pixels at 128 or 512 pixels at 512. Tiny means at most four or 64 pixels respectively. The 18 brown-spot pairs measure marked confusion. Unmatched predictions include fragments, boundary mismatches and possible false positives.

The training set, 30 development photos, 48 mask pairs, 894 screen photos and 23 external healthy-labelled photos had no exact cross-split file hashes. The 22 sealed images stayed excluded. The external healthy cohort was scored only after locking the primary choice. All 23 current configurations flagged 0/23. This tiny cohort was used in the prior round and provides no test of blast sensitivity. The screen and mask benchmarks have also been reused. One seed, shared sources, incomplete annotations and possible related photos limit generalization.

[Independent release review](Audit/Independent_review.md) · External totals (local) · External photo IDs (local) · [Healthy validation protocol](../12_Augmentation/Healthy/Validation_protocol.md) · Boundary check (local)

## Historical coverage

The combined CSV (local) contains all 81 historical configurations, including the earlier post-study fusion, plus 21 additional configurations. These rows include operating rules, aliases, controls and last-epoch diagnostics sharing weights. The two incumbent rows were recomputed and matched exactly. Earlier cutoffs and labels are unchanged. Blank loss fields indicate incomplete earlier identity records. The generic MobileNet reference also targeted brown spot. Internal seed and ensemble trials used different available subsets and remain separate.

Both grids and brown spot (local) · Fragment sizes (local) · Image-level totals (local) · Earlier internal trials (local) · Generic model logs (local) · [Last round](../12_Augmentation/README.md)

## Reproduction

From the Leafy AI project directory in PowerShell, use a source photo and a new PNG destination.

~~~powershell
.\Outputs\13_Hard_Negatives\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\new-mask.png"
.\Outputs\13_Hard_Negatives\Benchmark\run.ps1
~~~

The first command runs [the selected pipeline](Training/predict.ps1). The second [reproduces the tables](Benchmark/run.ps1) from the locked weights, original sources and saved probabilities. It rebuilds missing feature-derived maps and verifies hashes before scoring. Keep the prior model folders and project environment in place. See [training details](Training/README.md) for the experimental checkpoints.

The temporary 4.57 GB evaluation-feature batches under Maps have been removed. The [retained probabilities and cache guide](Maps/README.md) explain their automatic regeneration. Training and development features live separately under Training/cache. To include the follow-up on freshly streamed features, append `-Regional` to the benchmark command.

Recomputing A from source images took 136.4 s using three CPU threads. The raw probability maps matched the prior maps exactly. Both new models had identical encoder tensors to A. Cached 512 features permitted separate scoring of the trained decoders. Fresh single-photo predictions on 16 boundary cases agreed with the batch flags for A_filtered and HN_verify. Feature audit (local) · Release record (local)

## Separate encoder-feature exploration

A [second verifier](Region_verifier/Protocol.md) compared activations inside each candidate with activations in its surrounding area. A classifier fitted on training proposals could remove an entire frame only if all alert proposals lacked support. The test followed the main study and had no role in selecting the default. Its results remain separate from the 102-row comparison and external cohort.

It flagged 105/420 healthy-labelled photos and 447/474 blast-labelled photos, losing 5 prior blast flags. Small-reference hits were 27/116 and 23/133, with 0 and 0 earlier hits lost. Native unmatched components numbered 136, including 0 singletons. Did not meet the numerical gates. The default remains A_filtered.

Scores (local) · Individual screening results (local) · Matched IDs (local) · Independent scoring (local) · [Scoring script](Benchmark/regional13.py)
