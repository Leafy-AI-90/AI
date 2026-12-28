# Multiscale rice blast evaluation

**Joint found more small regions and kept every previous native blast alert. Healthy alerts stayed at 111/420, level with combined.** Joint did not clear the reduction goal. It also split more marked regions and lost two larger matches. The [default remains A_filtered](selected.json). Joint is an explicit research option.

Compare all 48 mask pairs (local) · [Full table](Benchmark/comparison.csv) · Decision (local) · [Fixed protocol](Benchmark/protocol.md) · [Independent verification](Audit/README.md)

## Optional follow-up after the primary study

The [joint_veto research mode](Blind/README.md) removed three additional healthy alerts, reaching **108/420 healthy alerts, 451/474 blast alerts and 39/116 and 33/133 small matches**. All paired masks remained unchanged from joint, including its two larger losses. This later experiment did not change the selection. Review the three changes (local) · [Supplemental results](Blind/Benchmark/README.md) · [Run explicitly](Blind/predict.ps1).

## What improved

| Native decode | A_filtered | Combined | Joint |
|---|---:|---:|---:|
| Healthy alerts / 420 | 114 | 111 | 111 |
| Blast alerts / 474 | 451 | 451 | 451 |
| Small matches at 128 / 116 | 27 | 34 | 39 |
| Tiny at 128 / 52 | 2 | 3 | 7 |
| Small matches at 512 / 133 | 23 | 26 | 33 |
| Tiny at 512 / 67 | 2 | 2 | 6 |
| All matches at 512 / 239 | 63 | 68 | 73 |
| Larger matches at 512 / 106 | 40 | 42 | 40 |

No prior small or tiny match from either control disappeared. The controls together had 35 distinct small matches at 128 and 28 at 512. The joint rule added four and five respectively beyond that union. At 128 all four were on PS78. At 512, PS77 #13 and #22 and PS78 #7, #20 and #43 were new. Only three of 48 mask photos qualified for full-resolution detail inference. Those three contain 84/133 small and 61/67 tiny targets. On other blast photos joint matched 19 of 49 small regions with no new ones beyond the controls. Region identities (local) and source breakdown (local).

The 451 retained blast alerts refer to different photos from the marked cohort. A photo alert needs eight connected pixels on the 128 grid. A strict lesion match requires a one-to-one assignment with at least 0.50 intersection over union (IoU). **Two larger marked lesions lost their matches** at the separation stage. BLAST2_031 #12 dropped from 0.528 to 0.312 IoU and PS76 #4 from 0.516 to 0.178. The separation rule restored the original A_filtered coverage in each case. Neither loss came from the later margin veto.

## Which change mattered

1. Separation protected nearby predictions from merging and recovered the small matches that combined had lost. At 512 it reduced merges from 10 to 8 and increased splits from 16 to 19. Small matches went from 26 to 28. At 128 they went from 34 to 35.
2. The detail rule added five native and four 128 matches using isolated proposals from a nine-tile pass of the existing model. Processing requires a prior alert and both original dimensions at least 1,024 pixels. Among the 894 Rifat screen images, 694 have suitable dimensions. A_filtered alerts on 432 of those, including 346 blast-labelled and 86 healthy-labelled images.
3. The new M head did not supply the extra strict matches. The separate test without M (local) kept 39 and 33 small matches with identical masks at 512. All 894 alert decisions (local) were identical. At 128 the unmatched count fell from 121 to 119 without M. Per-image attribution (local).
4. The margin rule rejected no additional alerts beyond the earlier healthy filter. Joint retained the same alert IDs as combined. This decision uses the original image and frozen A and context maps. Inference can skip the spatial work for a photo-only alert.

Paired stage counts and exact lost IDs (local) · Changed pixels (local) · Merged pairs (local) · [Fusion design](Fusion/README.md)

## All fixed comparisons

The loss column counts prior native blast alerts that disappeared. Small and tiny refer to the 512 grid here. Boundary F1 allows four pixels at 512. IoU and F1 are percentages.

| Configuration | Healthy | Blast | Lost | Small | Tiny | IoU | F1 | Splits | Merges | Unmatched | Singletons |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 114 | 451 | 0 | 23 | 2 | 31.617 | 45.713 | 17 | 8 | 136 | 0 |
| combined | 111 | 451 | 0 | 26 | 2 | 32.238 | 47.024 | 16 | 10 | 127 | 0 |
| M_raw | 139 | 457 | 1 | 25 | 2 | 31.273 | 45.561 | 84 | 8 | 936 | 726 |
| M_filtered | 121 | 452 | 1 | 28 | 3 | 32.127 | 46.833 | 21 | 8 | 135 | 0 |
| separate | 114 | 451 | 0 | 28 | 2 | 32.038 | 46.668 | 19 | 8 | 141 | 0 |
| detail | 114 | 451 | 0 | 33 | 6 | 32.068 | 46.957 | 19 | 8 | 142 | 0 |
| learned | 114 | 451 | 0 | 28 | 2 | 32.038 | 46.668 | 19 | 8 | 141 | 0 |
| fusion | 114 | 451 | 0 | 33 | 6 | 32.068 | 46.957 | 19 | 8 | 142 | 0 |
| margin | 111 | 451 | 0 | 23 | 2 | 31.617 | 45.713 | 17 | 8 | 136 | 0 |
| joint | 111 | 451 | 0 | 33 | 6 | 32.068 | 46.957 | 19 | 8 | 142 | 0 |

The aggregate goal was fewer than 111 healthy alerts, every previous native blast ID and improvements over 34 and 26 small matches. The engineering checks also required preservation of both earlier small and tiny sets, zero unmatched native single pixels, no increases beyond 127 unmatched predictions, 16 splits or 10 merges and no drop in native IoU or boundary F1 from combined. No configuration cleared the aggregate goal. Only the predeclared joint method could advance.

[Both grids and brown-spot controls](Benchmark/metrics.csv) · Region gains and losses (local) · Screen changes with historical flags (local) · All decisions (local)

## Training and twelve-pass check

Training updated 9,500 weights of a local RGB correction to A. SegFormer B0, the earlier heads and 256 context network remained frozen. Each of the 439 fit photos contributed one training view per epoch, totaling 5,268 exposures. Fit and development groups were disjoint for M. Exact hashes did not cross fit, development, the 48 pairs, the 894 screen photos or the 23 external healthy images. The development cohort cannot establish independence from the earlier systems. A had previously trained on two of the development photos containing all 11 tiny regions. B had also seen those two and all 36 healthy development photos. The other 30 photos had previously served in development. Exposure by source (local) · Split checks (local).

On development, A, selected epoch 4 and terminal epoch 12 had 15, 16 and 16 small matches out of 59. All twelve checkpoints missed all 11 tiny regions. All three flagged 15/15 blast photos. Healthy alerts were 8, 5 and 6 of 36 respectively. The preset development score chose epoch 4. The terminal diagnostic uses identical raw and filtered rules and does not change the decision. Both direct forms of M at epochs 4 and 12 missed Rifat0035, a prior native blast alert. More training increased direct matched counts and healthy alerts for M_filtered, with 21 native splits at epoch 4 and 23 at epoch 12.

| Method | Epoch | Healthy | Blast | Small 128 | Small 512 | Tiny 512 | IoU 512 % | F1 512 % | Splits | Unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M_raw | 4 | 139 | 457 | 27 | 25 | 2 | 31.273 | 45.561 | 84 | 936 |
| M_raw | 12 | 138 | 460 | 32 | 32 | 3 | 32.789 | 47.369 | 73 | 821 |
| M_filtered | 4 | 121 | 452 | 27 | 28 | 3 | 32.127 | 46.833 | 21 | 135 |
| M_filtered | 12 | 124 | 456 | 31 | 30 | 3 | 33.543 | 49.116 | 23 | 142 |

[Training details](Training/README.md) · Learning curves (local) · Epoch 4 vs 12 alerts (local) · Terminal target changes (local)

## Native deployment parity

The [shared reader](Benchmark/native.py) decodes full RGB data using EXIF orientation. It matched the earlier native reader on all 942 inputs. The 48 mask-pair maps reproduced exactly. The 894 screen maps used 700 fresh native passes and 194 cached probability triples with byte-identical RGB inputs. All 192 prior binary masks and both control flag sets were verified. Both native controls identified the same 451 blast photos. The earlier reduced JPEG screen identified 452, with three IDs lost and two gained on changing to native. A_filtered and combined had 115 and 113 historical healthy alerts respectively. These figures answer different decoding conditions.

The alert shortcut matched all six full spatial modes on all 48 pairs and 6 additional screen examples. Joint flags were also checked against a separate replay on all 894 photos. After writing the decision, the reused external healthy check recorded A_filtered 2/23, combined 2/23, M_filtered 2/23, joint 2/23. All ten methods flagged ORYSA_18 and ORYSA_25 here. Their source files are 3984×2656 with EXIF orientation 8. The earlier draft loader used 996×664 without rotation and previously reported zero alerts. A paired test of resolution and orientation (local) reproduced zero alerts at both resolutions in the stored orientation and two at both resolutions after EXIF correction for A_filtered, combined and joint. Orientation accounts for the change on this sample. Photo labels do not localize disease. Neither the repeated comparisons nor a small external healthy check establish performance on new material.

Decoder audit (local) · Legacy and native controls (local) · [Eligibility and flag changes](Benchmark/screen.csv) · Full vs fast screen sample (local) · Independent alert replay (local) · All external results (local)

## Run from the Leafy AI project root

Use fresh PNG output names. The first command uses the tested default (local), the second requests joint explicitly. The third rebuilds the comparison using the existing weights, mappings and data.

~~~powershell
.\Outputs\17_Multiscale\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\default.png"
.\Outputs\17_Multiscale\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\joint.png" -Mode joint
.\Outputs\17_Multiscale\Benchmark\run.ps1
~~~

[Benchmark script](Benchmark/run.ps1) · Probability cache (local) · All masks (local) · [Earlier diagnosis](../16_Diagnosis/README.md)
