# Encoder fine-tuning and healthy-photo study

**Keep A_filtered.** FT_dual left all 894 photo decisions unchanged. It flagged 115/420 healthy-labelled photos and 452/474 blast-labelled photos. It retained the same 27/116 small matches at 128 and 23/133 at 512, including only two tiny matches on each grid. Unmatched 512 components increased from 136 to 142.

Selected configuration (local) · Current scores (local) · Full 123-row comparison (local) · [Healthy photos and sources](Healthy/README.md) · [Training details](Training/README.md) · [Independent review](Audit/README.md)

## Decision

The primary scorecard (local) tracks previous, lost and gained target identities for every mode. The strict goal required fewer than 115 healthy-labelled alerts among 420 photos, retention of all 452 prior blast-labelled flags among 474, and gains above 27/116 and 23/133 small references without losing earlier matches, including tiny targets. Adoption also required at most 136 unmatched native components and zero unmatched native single pixels. The sole eligible primary was FT_dual. The [benchmark protocol](Benchmark/protocol.md) was saved before the first training run. The training team saved [the training protocol](Training/protocol.md) after optimization began and before its first checkpoint. The [supplement](Benchmark/secondary.md) was documented before either primary arm was scored.

- No configuration met all three requested goals.
- No other rule improved a healthy or small-target endpoint while preserving every required ID and avoiding more healthy alerts.

All rules except the primary are diagnostic. Control denotes this study’s decoder-only continuation. In the combined CSV its first-stage prefix is decoder14 to distinguish it from the prior hard-negative control. A new hit cannot cancel the loss of a prior photo or small target. The two grids use different connected components, so their hit counts should be interpreted separately.

## Main comparison

FT updates all four SegFormer B0 encoder stages and the pyramid decoder. Control updates the decoder alone. Both see the same augmentations in the same order. Raw measures the network alone. Filtered replaces the 512 branch of the earlier pipeline. Dual uses the trained branch to verify alerts and recover small components. The native columns measure 512 outputs. Both IoU scores and marked brown-spot confusion appear in the detailed table (local).

| Rule | Healthy /420 | Blast /474 | Lost blast | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 512 | External /23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 31.62% | 0 |
| FT_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.63% | 0 |
| control_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.62% | 0 |
| FT_filtered | 113 | 451 | 1 | 26 | 2 | 23 | 0 | 2, 2 | 140 | 0 | 31.82% | 0 |
| control_filtered | 121 | 453 | 0 | 26 | 2 | 23 | 0 | 2, 2 | 140 | 0 | 32.14% | 0 |
| FT_raw | 132 | 455 | 1 | 26 | 2 | 20 | 3 | 2, 1 | 1118 | 925 | 30.85% | 0 |
| control_raw | 140 | 456 | 0 | 26 | 2 | 22 | 1 | 2, 1 | 1128 | 931 | 31.19% | 0 |
| A_raw | 136 | 456 | 0 | 27 | 0 | 20 | 3 | 2, 1 | 1140 | 932 | 30.62% | 0 |

### Effect of changing the encoder

Each row is the first configuration minus its reference. Negative counts mean fewer flags, matches or unmatched components. Pairing the two training arms isolates encoder updates under the training and development-selection recipe. If their chosen epochs differ, training duration differs as well.

| Configuration | Reference | Healthy | Blast | Small 128 | Small 512 | Unmatched 512 |
|---|---|---:|---:|---:|---:|---:|
| FT_raw | control_raw | -8 | -1 | +0 | -2 | -10 |
| FT_filtered | control_filtered | -8 | -2 | +0 | +0 | +0 |
| FT_dual | control_dual | +0 | +0 | +0 | +0 | +0 |
| FT_dual | A_filtered | +0 | +0 | +0 | +0 | +6 |
| FTplus_dual | FT_dual | +0 | +0 | +0 | +0 | +0 |
| controlplus_dual | control_dual | +0 | +0 | +0 | +0 | +0 |

All paired comparisons (local) · Added and removed flags (local) · All prior blast IDs (local)

### Equal exposure check

FT selected epoch 2 and the decoder-only control selected epoch 1. The control’s first two development scores tied, so the earlier checkpoint won. Their selected weights had seen 890 and 445 image presentations, respectively. The [additional check](Benchmark/same_epoch.md) compares both at epoch 2, after 66 optimizer updates and 890 identical image presentations each. It was specified while the control was still training, before its screening results. It does not affect selection.

| Epoch 2 | Healthy | Blast | Prior blast lost | Small 128 | Lost | Small 512 | Lost | Native unmatched |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_filtered | 113 | 451 | 1 | 26 | 2 | 23 | 0 | 140 |
| control2_filtered | 120 | 453 | 0 | 26 | 2 | 23 | 0 | 141 |
| FT_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 142 |
| control2_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 143 |

These decoder epoch 2 diagnostics are separate from the 123-row table and external check. Additional scores (local) · Per-photo decisions (local) · Small references (local)

## Identity audit

Prior blast-labelled IDs lost by FT_dual were none. Of 96 paired outputs across 48 mask pairs and two grids, 8 changed relative to A_filtered. Independent pixel accounting (local)

| Rule | Grid | Lost small targets | Added small targets |
|---|---:|---|---|
| FT_dual | 128 | none | none |
| FT_dual | 512 | none | none |
| FT_filtered | 128 | PS78 #3, PS81 #5 | Blast/BLAST2_031.JPG #2 |
| FT_filtered | 512 | none | none |
| FTplus_dual | 128 | none | none |
| FTplus_dual | 512 | none | none |

All changed references (local) · Prior matches (local) · Small and tiny gains and losses (local) · Fragmentation (local)

## Extra healthy source and one more training pass

The [secondary continuation](Benchmark/secondary.md) added 32 reviewed AACS field images, taking the unique training pool from 445 to 477. It continued from the development-selected checkpoints for one pass with fresh augmentations. The extra source, pass and augmentation seed all changed. The comparison cannot attribute a difference to the additional photos alone. FTplus_filtered matched an additional native target on PS79, region 12. It lost the same two 128 targets and the same blast-labelled photo as FT_filtered. It had no role in the release choice.

| Rule | Healthy /420 | Blast /474 | Lost blast | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 512 | External /23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FTplus_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.62% | 0 |
| controlplus_dual | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.63% | 0 |
| FTplus_filtered | 113 | 451 | 1 | 25 | 2 | 24 | 0 | 2, 2 | 139 | 0 | 31.86% | 0 |
| controlplus_filtered | 120 | 453 | 0 | 26 | 2 | 23 | 0 | 2, 2 | 140 | 0 | 32.16% | 0 |
| FTplus_raw | 129 | 454 | 1 | 25 | 2 | 20 | 3 | 2, 1 | 1102 | 901 | 30.93% | 0 |
| controlplus_raw | 138 | 456 | 0 | 26 | 2 | 22 | 1 | 2, 1 | 1117 | 917 | 31.23% | 0 |

## Protection and recovery rules

Suppress removes a frame only if the student has no eight-pixel alert and no local 0.90 support, and either the frozen 256 branch lacks local 0.85 support or a previous colour check indicates a rim, green or streak artifact. The local area is a two-pixel dilation of A_filtered at 128. Recover can add isolated components only to previously flagged frames. It requires peak A probability of 0.70, separation from old regions and areas of 1–31 pixels at 128 or 8–511 pixels at 512. Dual applies both decisions. Recovery alone cannot rescue an entirely missed photo. Suppression can remove a true alert.

| Rule | Healthy /420 | Blast /474 | Lost blast | Small /116 | Lost | Native /133 | Lost | Tiny /52, /67 | Unmatched 512 | Singles | IoU 512 | External /23 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| FT_suppress | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 31.62% | 0 |
| FT_recover | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.63% | 0 |
| control_suppress | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 31.62% | 0 |
| control_recover | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.62% | 0 |
| FTplus_suppress | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 31.62% | 0 |
| FTplus_recover | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.62% | 0 |
| controlplus_suppress | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 31.62% | 0 |
| controlplus_recover | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 142 | 0 | 31.63% | 0 |

[Fixed evaluation rules](Benchmark/protocol.md) · [Policy code](Training/verification.py) · Synthetic cutoff checks (local)

## Training and checkpoint selection

Training used PyTorch with AdamW. The primary arms each saw 71 blast photos, 93 brown-spot competitors, 95 approved partial annotations and 186 healthy-labelled photos. The 186 comprise 132 earlier [RiceLeafBD](https://data.mendeley.com/datasets/sjkptpgv79/1) photos and 54 additional originals from that source. The separate continuation added 32 [AACS field photographs](https://github.com/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification/tree/b0fedea3cf0e5da17d735d89620e7d5a0613df6c). Each primary arm had 1,335 exposures over three epochs. Each secondary arm had one additional pass on 477 photos, including 218 healthy-labelled originals. An augmented view is another exposure to the same photo. It does not increase the count of independent originals.

The paired continuations were checked for identical transformed image hashes and order within each stage. The image and label transformations used right-angle rotations and flipping. The supervised branch retained the full frame and transformed each label with its photo. Brightness varied by up to 5%, gamma by 4% and colour channels by 2%. Healthy images used 434–512 pixel square crops resized to 512, with brightness varying by up to 13%, gamma by 12% and colour channels by 5.5%. The blur probability was 15%. The training loss emphasized small regions, penalized reductions on strong prior foreground and used both average and high-scoring healthy negative pixels.

| Arm | Parameters updated | Chosen epoch | Development IoU | Dev small /21 | Dev blast alerts | Training seconds |
|---|---:|---:|---:|---:|---:|---:|
| FT | 3,346,288 | 2 | 52.85% | 9 | 13 | 416.7 |
| control | 26,896 | 1 | 52.95% | 8 | 13 | 370.1 |
| FTplus | 3,346,288 | 1 | 52.81% | 8 | 13 | 360.2 |
| controlplus | 26,896 | 1 | 52.95% | 8 | 13 | 213.6 |

Checkpoint choice used 30 development photos only. The development score combined foreground overlap, marked brown confusion, small-target recall and penalties for losing earlier small matches or blast-labelled alerts. A originally matched 9/21 small development references and flagged 13 blast-labelled development photos. These are different from the benchmark targets and from the separate 894-photo screen.

Verified training records (local) · First-stage training IDs (local) · First-stage transforms (local) · Additional photos (local) · Scope check (local)

## Limits and history

The 894-photo screen uses weak source labels. Any eight-connected predicted region with at least eight positive pixels at 128 flags a photo. This does not verify lesion localization or confirmed disease status. The mask benchmark evaluates 30 blast-labelled and 18 brown-spot pairs. One-to-one assignment maximizes summed IoU, with a minimum of 0.50. Small areas are below 32 pixels at 128 or 512 at 512. Tiny means at most four or 64 pixels. Unmatched components include boundary errors, fragments and possible false positives.

The 23 external healthy-labelled representatives were scored after locking the primary selection. All 22 current configurations flagged zero of these 23 photos. These images were used in earlier studies and cannot measure blast sensitivity. There was no exact cross-split file overlap. Shared plant or camera effects remain possible. One seed and repeatedly used evaluation sets limit generalization. The sealed 22 were excluded.

The combined history includes 103 earlier configurations, including the previous regional follow-up, plus 20 new operating configurations. A_raw and A_filtered were reproduced. Some historical rows share weights, and earlier pass fields reflect their own criteria. This study's matched control is labelled decoder14 in cross-study CSVs and control in the current-only tables. Internal seed and generic model comparisons have different coverage.

Screen totals (local) · External photo IDs (local) · Earlier seed and ensemble trials (local) · Generic model records (local)

## Run from the project directory

~~~powershell
.\Outputs\14_Encoder\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\new-mask.png"
.\Outputs\14_Encoder\Benchmark\run.ps1
~~~

Use an existing RGB image and a fresh output path. The first command reads the locked selection (local). The second [reproduces the benchmark](Benchmark/run.ps1) from the retained probability maps in Maps and regenerates missing maps from locked checkpoints. The project environment, source photographs and earlier model folders must remain available.
