# Rice leaf augmentation study

**Keep the previous A_filtered pipeline.** No primary mode reduced healthy alerts while retaining the required photo and target IDs and meeting the fragmentation limits. Selected configuration (local) · [Prediction instructions](Training/README.md) · All 80 configurations (local)

The selected pipeline flagged 115/420 healthy-labelled and 452/474 blast-labelled photos. It kept all 452 previously flagged blast IDs. Small targets matched at 27/116 on the 128 grid and 23/133 on the 512 grid, including 2/52 and 2/67 tiny targets. The 512 output had 136 unmatched components and 0 unmatched single pixels. The low small-target recall remains a substantial limitation.

## What changed

D increased native overlap to 34.78% and flagged seven additional blast-labelled photos. It also added 20 healthy alerts. Four small targets disappeared from the 128-grid matches and four different ones appeared. A tie at 27 therefore hides a loss. The [training audit](Training/README.md) found the targeted zoom kept 97 of 97 selected targets but retained only 211 of 318 secondary small marks, compared with 312 under geometry alone. This is a possible explanation for the trade-off.

E added healthy examples to D and removed 52 healthy alerts relative to D. Relative to the deployed A filter, E removed 32 healthy alerts and 13 blast alerts. It lost four prior small matches at each resolution, with two new matches at 512. The stricter E confirmation requiring both cues removed just one healthy alert while dropping two blast alerts. Lost and gained targets (local) · Paired photos (local)

## Five requested configurations and matched continuation control

A reuses the original 512 checkpoint. B adds geometric transforms during one extra training pass. C adds lighting changes to B’s recipe. D also zooms on small targets. E adds 132 healthy-labelled negatives to D’s recipe. The separate legacy control continues training with right-angle rotations, flipping and mild colour jitter. Every continuation starts from A independently. None starts from another continuation.

Raw shows each network alone. Filtered replaces the 512 network in the previous bright_union_debris pipeline, keeping the context model and filtering rules fixed. Losses are missing IDs relative to A_filtered. Added detections cannot cancel a missing ID. IoU is pooled on 30 blast-labelled mask pairs. The 18 brown-spot pairs measure marked confusion separately.

| Model and rule | Healthy /420 | Blast /474 | Lost blast IDs | Small /116 | Lost small | Native small /133 | Lost native | Tiny /52, /67 | Unmatched 512 | Singletons | IoU 128 | IoU 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_raw | 136 | 456 | 0 | 27 | 0 | 20 | 3 | 2, 1 | 1140 | 932 | 30.80% | 30.62% |
| A_filtered | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| B_raw | 138 | 456 | 0 | 26 | 1 | 20 | 3 | 2, 1 | 1158 | 953 | 30.71% | 30.54% |
| B_filtered | 119 | 453 | 0 | 26 | 1 | 22 | 1 | 2, 1 | 139 | 0 | 30.70% | 31.52% |
| C_raw | 138 | 456 | 0 | 26 | 1 | 20 | 3 | 2, 1 | 1131 | 936 | 31.05% | 30.88% |
| C_filtered | 119 | 453 | 0 | 26 | 1 | 22 | 1 | 2, 1 | 136 | 0 | 31.03% | 31.84% |
| D_raw | 154 | 462 | 0 | 28 | 4 | 23 | 1 | 5, 2 | 1085 | 888 | 34.33% | 34.00% |
| D_filtered | 135 | 459 | 0 | 27 | 4 | 22 | 3 | 4, 2 | 144 | 0 | 34.31% | 34.78% |
| E_raw | 96 | 443 | 10 | 23 | 4 | 20 | 5 | 2, 0 | 1083 | 886 | 30.58% | 30.43% |
| E_filtered | 83 | 439 | 13 | 23 | 4 | 21 | 4 | 2, 1 | 141 | 0 | 30.56% | 31.44% |
| legacy_raw | 139 | 456 | 0 | 27 | 1 | 20 | 3 | 2, 1 | 1096 | 892 | 30.34% | 30.15% |
| legacy_filtered | 120 | 452 | 0 | 27 | 1 | 23 | 0 | 2, 2 | 137 | 0 | 30.32% | 31.13% |

## Effects of training and filtering

Changes below are after minus before. A negative healthy count means fewer healthy-labelled alerts. B against A combines an extra training pass with changed transforms. B against legacy compares two transform bundles. C against B, D against C and E against D isolate the corresponding additions for one seed and this training schedule.

| Before | After | Difference tested | Healthy | Blast | Small 128 | Small 512 | Unmatched 512 | IoU 512, points |
|---|---|---|---:|---:|---:|---:|---:|---:|
| A_raw | legacy_raw | continuation under legacy transforms | +3 | +0 | +0 | +0 | -44 | -0.470 |
| A_raw | B_raw | continuation plus geometry | +2 | +0 | -1 | +0 | +18 | -0.087 |
| legacy_raw | B_raw | geometry versus legacy transform bundle | -1 | +0 | -1 | +0 | +62 | +0.383 |
| B_raw | C_raw | lighting | +0 | +0 | +0 | +0 | -27 | +0.342 |
| C_raw | D_raw | targeted zoom | +16 | +6 | +2 | +3 | -46 | +3.124 |
| D_raw | E_raw | healthy negatives | -58 | -19 | -5 | -3 | -2 | -3.572 |
| A_filtered | legacy_filtered | continuation under legacy transforms | +5 | +0 | +0 | +0 | +1 | -0.482 |
| A_filtered | B_filtered | continuation plus geometry | +4 | +1 | -1 | -1 | +3 | -0.093 |
| legacy_filtered | B_filtered | geometry versus legacy transform bundle | -1 | +1 | -1 | -1 | +2 | +0.390 |
| B_filtered | C_filtered | lighting | +0 | +0 | +0 | +0 | -3 | +0.317 |
| C_filtered | D_filtered | targeted zoom | +16 | +6 | +1 | +0 | +8 | +2.937 |
| D_filtered | E_filtered | healthy negatives | -52 | -20 | -4 | -1 | -3 | -3.343 |
| A_raw | A_filtered | fixed filtering | -21 | -4 | +0 | +3 | -1004 | +0.994 |
| B_raw | B_filtered | fixed filtering | -19 | -3 | +0 | +2 | -1019 | +0.988 |
| C_raw | C_filtered | fixed filtering | -19 | -3 | +0 | +2 | -995 | +0.963 |
| D_raw | D_filtered | fixed filtering | -19 | -3 | -1 | -1 | -941 | +0.776 |
| E_raw | E_filtered | fixed filtering | -13 | -4 | +0 | +1 | -942 | +1.005 |
| legacy_raw | legacy_filtered | fixed filtering | -19 | -4 | +0 | +3 | -959 | +0.982 |

The fixed A filter removed 21 healthy-labelled alerts and four blast-labelled alerts relative to raw A. The requirement to preserve sensitivity is relative to the deployed A_filtered pipeline. A flag on a blast-labelled image does not verify correct localization. A healthy label is a proxy for absence of symptoms.

## Conservative confirmation modes

These modes retain the previous filtered mask unless an additional 512 model lacks an eight-pixel alert and the prior prediction also looks ambiguous. RGB tests a rim, green background or elongated glare cue. Context tests for a peak below 0.85 from the frozen 256 model. Both and either combine these tests. A confirmation rule can suppress a whole mask. It cannot add a missed lesion.

| Model and rule | Healthy /420 | Blast /474 | Lost blast IDs | Small /116 | Lost small | Native small /133 | Lost native | Tiny /52, /67 | Unmatched 512 | Singletons | IoU 128 | IoU 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_rgb | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| A_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| A_both | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| A_either | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| B_rgb | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| B_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| B_both | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| B_either | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| C_rgb | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| C_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| C_both | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| C_either | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| D_rgb | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| D_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| D_both | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| D_either | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| E_rgb | 112 | 449 | 3 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| E_context | 103 | 444 | 8 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| E_both | 114 | 450 | 2 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| E_either | 101 | 443 | 9 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| legacy_rgb | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| legacy_context | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| legacy_both | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |
| legacy_either | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |

## Separate exploratory fallback

The [D versus E protocol](Training/paired_protocol.md) was set while E was still training, after the first continuation results. E_de suppresses the prior mask when D reaches 0.90 somewhere in or within two pixels of the prior filtered 128-grid prediction, and E stays below 0.50 throughout that neighborhood. It is evaluated separately and eligible only if no primary test qualifies.

| Model and rule | Healthy /420 | Blast /474 | Lost blast IDs | Small /116 | Lost small | Native small /133 | Lost native | Tiny /52, /67 | Unmatched 512 | Singletons | IoU 128 | IoU 512 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E_de | 115 | 452 | 0 | 27 | 0 | 23 | 0 | 2, 2 | 136 | 0 | 30.79% | 31.62% |

## Evidence and limits

The [frozen protocol](Benchmark/protocol.md) requires fewer than 115 healthy-labelled alerts, all previously flagged blast and matched small or tiny IDs, no unmatched native single pixels and at most 136 unmatched native components. Photo flags use eight connected positive pixels at 128. The region assignment uses maximum summed IoU with matches at least 0.50. The 128 and 512 component counts differ because resizing changes connections. Unmatched regions can include fragments, boundary mismatches and spurious predictions.

The 512 encoder and pyramid head were both updated for 33 steps per continuation with seed 123. Every continuation received 259 supervised images, including 164 from the original fit set and 95 approvals. Of these, 76 approvals were already among the 240 images used to train A. E also saw 132 healthy-labelled images for 391 unique training files. Exact file hashes were disjoint across training, 30 development images, 48 benchmark pairs and 894 screening photos. The sealed 22 were excluded. No threshold was recalibrated.

The A checkpoint hash and all original screen flag, area and largest-component records were checked. The 48 raw and 48 filtered A masks matched prior masks pixel for pixel at both grids. A second scoring implementation checked the selected 96 mask outputs and target identities. Relative to A_filtered, 0 of these outputs changed. Fresh single-photo inference checked 16 photos around the eight-pixel cutoff or removed by the selected rule. Alert disagreements numbered 0. A separate check of 5 native masks found 0 differing pixels.

The original screen and masks have been used in previous development. Exact file disjointness cannot exclude near-duplicates, shared plants or camera effects. All comparisons are exploratory. One seed and one training pass cannot establish that a transform is beneficial or harmful more generally.

## Full history and reproduction

The combined table includes 43 previously reported model and filtering configurations and 36 new arm and operating-mode rows plus one exploratory fallback. Multiple rows share each set of weights. Earlier rows retain their original cutoffs. Blank loss and pass fields on the historical rows mean no new identity check against A_filtered. The generic MobileNet also marked brown spot by design. Separate internal trials and ensembles have different available partitions.

Full comparison (local) · Both grids and brown spot (local) · Photo totals (local) · Fragmentation (local) · Prior seed and ensemble trials (local) · Generic model history (local)

Paired contrasts (local) · Changed photo IDs (local) · Changed target IDs (local) · Selected mask audit (local) · Cohort checks (local) · [Training records](Training/) · [Healthy source records](Healthy/)

Run [the reproduction script](Benchmark/run.ps1) with the project environment intact. It verifies checkpoint and map hashes, regenerates missing continuation maps from the locked checkpoints, scores all six arms and runs independent checks. Prior frozen probability maps supply A and the 256 context. The per-arm subfolders contain all screen records, masks, scores and region identities. The first 43 historical rows come from the previous benchmark.

## Independent healthy-labelled photos

23 source-labelled photos remained after grouping. A_filtered flagged 0/23. D alone flagged one representative, ORYSA_5, with a nine-pixel component at the eight-pixel cutoff. A zero on this small sample does not establish a zero false-alert rate. This separate check used the locked models and rules after selection. It does not measure blast sensitivity or verify plant health. Shared plants, location and camera conditions may reduce the independent sample size.

| Model | Raw alerts | Filtered alerts |
|---|---:|---:|
| A | 0 | 0 |
| B | 0 | 0 |
| C | 0 | 0 |
| D | 1 | 1 |
| E | 0 | 0 |
| legacy | 0 | 0 |

The screen decoder used JPEG draft at 480 × 480 and preserved stored orientation. [Protocol](Healthy/Validation_protocol.md) · Manifest (local) · All operating modes (local) · Per photo (local)

## Separate post-study check

The [uncertainty rule](Training/fusion_protocol.md) was defined after reviewing the trial aggregates. It flagged 114/420 healthy-labelled and 449/474 blast-labelled photos, dropping 3 previously flagged blast IDs. It matched 27/116 and 23/133 small references with 0 and 0 previous hits lost. There were 136 unmatched native regions and 0 unmatched native singletons. This follow-up sits outside the 80-row table, locked selection and independent validation. Scores (local) · [Script](Training/fusion_score.py)
