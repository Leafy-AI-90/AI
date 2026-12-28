# Native detail and context trial

**Decision.** Keep this branch out of the operational model. Fine-tuning the fourth encoder stage improved development crop Dice in the paired-view experiment across all three seeds. No tested checkpoint changed the number of strictly matched small or tiny lesions in the locked additive mask comparison.

| View and training | Selected epochs, seeds 3101 / 3102 / 3103 | Selected development crop Dice |
|---|---|---|
| Native and neighbourhood, frozen | 16 / 16 / 16 | 0.280 / 0.237 / 0.286 |
| Native and neighbourhood, stage four | 16 / 16 / 16 | 0.436 / 0.328 / 0.396 |
| Add full frame, frozen | 16 / 2 / 2 | 0.197 / 0.145 / 0.150 |
| Add full frame, stage four | 16 / 8 / 16 | 0.345 / 0.166 / 0.213 |

The paired stage-four ensemble won on development. In the whole-frame arm, seed 3102 fell from 0.166 at epoch eight to 0.019 at epoch sixteen. The selected mask threshold and the negative-control gate were calibrated separately at each checkpoint. The scores reflect both the trained network and the resulting thresholds.

The selected ensemble alone alerted on 4 healthy-labelled and 51 blast-labelled photos. Combining it with the previously recorded Joint_veto alerts raised healthy-labelled alerts from 108 to 110 and blast-labelled alerts from 451 to 452. The new alerts were Healthy0008, Healthy0147 and Rifat0427. The Rifat0427 alert appeared in two seeds. A photo label cannot establish correct localization.

| Eight-window additive screen | Healthy-labelled / 420 | Blast-labelled / 474 | Prior blast IDs lost |
|---|---:|---:|---:|
| Joint_veto | 108 | 451 | 0 |
| Paired frozen | 109 | 451 | 0 |
| Paired stage four, selected | 110 | 452 | 0 |
| Whole-frame frozen | 109 | 453 | 0 |
| Whole-frame stage four | 111 | 453 | 0 |

No ensemble reduced the number of healthy alerts. Screen candidates (local) contain the source pixel coordinates, seed scores and projected candidate areas. In screen.csv (local) the candidate and per-model columns are independent branch flags. The after column is the union of the selected branch and the original flag.

| Locked mask comparison on 30 blast photos | Small | Tiny | Unmatched | Splits | Merges |
|---|---:|---:|---:|---:|---:|
| Joint_veto at 128 | 39/116 | 7/52 | 121 | 19 | 6 |
| Plus selected ensemble at 128 | 39/116 | 7/52 | 121 | 19 | 6 |
| Joint_veto at 512 | 33/133 | 6/67 | 142 | 19 | 8 |
| Plus selected ensemble at 512 | 33/133 | 6/67 | 142 | 19 | 8 |

Across 12 selected checkpoints and four ensembles, no previously matched object was lost and none was gained on either grid. Three individual checkpoints added one unmatched prediction each on the 512 grid. The selected ensemble produced the same matched IDs, including the 40 larger matches at 512. Its window coverage (local) isolates two limits. At 512 the proposals touched 35 of 133 small references including 9 of 67 tiny references. No window touching those nine tiny objects passed the two-seed verification threshold. Only six tiny objects were touched inside the central 24-pixel square. A window can intersect an object without producing a successful detection.

## Exploratory 64-window stress test

After seeing the sparse proposal coverage, the [secondary experiment](dense.py) retained the 12 checkpoints and raised the cap to 64, checking the first eight points against the original generator. Every paired and whole-frame model was measured with its locked verification threshold and with that threshold removed. Ungated masks still come from the same context-conditioned decoder. No benchmark labels enter proposal ranking, thresholds or inference.

Coverage (local) rose from 35 to 72 small references and from 9 to 20 tiny references at 512. Fourteen tiny references were near window centres, yet none of the twenty touched references had a window clearing the paired stage-four verification vote. Removing the gate increased tiny recall at substantial cost.

| Paired stage four on 30 blast masks | Small | Tiny | Unmatched | Splits | Prior matches lost |
|---|---:|---:|---:|---:|---:|
| Gated alone, 128 | 9 | 0 | 8 | 1 | 75 |
| Ungated alone, 128 | 29 | 11 | 183 | 13 | 60 |
| Gated plus Joint_veto, 128 | 42 | 7 | 125 | 19 | 0 |
| Ungated plus Joint_veto, 128 | 45 | 10 | 254 | 22 | 0 |
| Gated alone, 512 | 9 | 0 | 10 | 1 | 68 |
| Ungated alone, 512 | 27 | 9 | 205 | 15 | 56 |
| Gated plus Joint_veto, 512 | 36 | 6 | 146 | 19 | 0 |
| Ungated plus Joint_veto, 512 | 39 | 9 | 282 | 21 | 0 |

All diagnostic arms (local) · Target identities (local) · Unmatched components (local) · Per-photo changes (local)

The [development sweep](development.py) scored the paired stage-four candidate path alone against 512-grid masks. Both caps produced zero alerts on 53 negative controls with the existing gate. Increasing the cap raised small matches from one to five, with tiny matches unchanged at one. All four extra matches came from PS41, previously used to train A. Unmatched predictions rose from two to three. A sweep of shared thresholds (local) found no configuration that improved small or tiny counts while preserving both zero negative alerts and at most two unmatched predictions. Verification removed entirely yielded two tiny matches and 84 unmatched predictions on blast photos, with 18 negative-control alerts. No dense independent photo rule was selected or run across the 894-photo screen.

## Segmentation only on previously positive photos

The [positive-only replay](overlay.py) tests the 64-window gated branch only as a mask overlay after an existing Joint_veto alert. The original photo flag is returned unchanged. Every added component must be separate from the prior mask. The replay verifies the dense candidate trace and recomputes all windows on the eight photos with surviving candidates. No original pixel was removed. Full masks at 128 (local) and 512 (local) include the prior, positive-only and all-photo versions for direct comparison.

The three new matches are PS79 regions 8, 13 and 15 on both grids. No tiny or larger match changed and no prior match was lost. All 48 positive-only masks at each grid were identical to the versions allowing additions on any photo. Every changed photo was already flagged. Matched IDs (local) · Per-photo changes (local) · Unmatched components (local)

| Photo | Unmatched at 128, before → after | Unmatched at 512, before → after | Matched at 512, before → after |
|---|---:|---:|---:|
| Blast/BLAST2_049.JPG | 11 → 12 | 13 → 14 | 6 → 6 |
| Blast/BLAST2_072.jpg | 2 → 3 | 2 → 3 | 2 → 2 |
| PS79 | 32 → 33 | 34 → 35 | 3 → 6 |
| PS81 | 1 → 2 | 3 → 4 | 6 → 6 |

At 512 the overlay added 517 reference pixels and 875 outside-reference pixels. The pooled IoU moved from 0.32068 to 0.32116. All 157,576 previous true-positive pixels and 30,449 previous false-positive pixels remained. Excluding PS79 leaves no match gain and three additional unmatched components.

On the historical screen the positive-only rule (local) preserves all 108 healthy-labelled and 451 blast-labelled alerts by construction. No new flag can arise and no previous flag can disappear. These counts are a direct consequence of the rule. They do not measure localization performance on those 894 photos.

The diagnostic arms were designed after inspecting the locked trial. Their results are exploratory and do not enter model selection. Gains confined to one source photo, more unmatched regions and no change in tiny recovery under verification argue against replacing the current pipeline.

## What changed

[Paired training](trial.py) uses 64 × 64 pixels cropped directly from the original photo and a 256 × 256 neighbourhood reduced to 64 × 64. [Whole-photo training](whole.py) adds a third view of the entire frame at 64 × 64. This captures the full visible leaf where the source includes it. It does not isolate each leaf. All three views use the same frozen prefix of the previously trained SegFormer B0 A model. The native view supplies stride-four and stride-eight features and RGB values for mask prediction. The final encoder stage pools the views for candidate verification and conditions the decoder. The third view changes the verifier input width and parameter count, so this comparison includes that capacity change.

The controls freeze the encoder. The corresponding fine-tuned arms update its entire fourth stage, including the patch projection, two transformer blocks and final normalization. Each run starts from the same A weights. The training histories (local) and whole-photo histories (local) record the L2 norm of the encoder weight changes. It stays zero for frozen runs. AdamW learning rates were 0.002 for the decoder and verifier and 0.00002 for the encoder. The objective sums pixelwise weighted binary cross-entropy, positive-window Dice loss and 0.45 times candidate binary cross-entropy. The frozen features were cached in memory only.

## Data and selection

The round 17 roster (local) supplies 439 fit photos and 68 development photos. Fit includes 69 blast masks, 95 approved partial masks, 93 brown spot controls and 182 healthy controls. Unknown pixels in partial masks were ignored. The negative photo classes were treated as negative for blast. None of the 894 historical screen photos or 48 mask benchmark photos were used to fit these heads or choose checkpoints. The round 17 overlap check (local) and source-byte checks cover exact duplicates. Roster groups include known families and near-duplicate matches. Undocumented repeats of a leaf remain possible. This trial keeps the separately reviewed cases out of the encoder training pool.

Each fit photo provides two cached views with paired random rotations, reflections and crop shifts. The crop manifest (local) is byte-identical across experiments. Each epoch means eight updates, each with 16 positive and 16 negative group draws. Each epoch uses a fixed sampling budget and can omit some examples. Development has 544 unaugmented proposal windows from 15 blast, 17 brown spot and 36 healthy photos. The starting A weights had already seen two development blast photos, PS26 and PS41, which supply all eleven tiny development objects. Historical evaluation pools have influenced earlier work. Neither the development score nor historical regression results establish an independent field rate.

Epoch comparison (local) gives pooled pixel Dice over proposed windows in development blast photos after candidate verification. A true window in the history contains some marked pixels and passed verification. Windows may overlap. This measure can reward overlapping windows on one object. Strict one-to-one matching was computed separately on full benchmark masks. At each scheduled epoch the verification threshold is the higher of 0.5 and the maximum development negative score. Predictions must exceed it. This forces zero negative development windows by construction. The mask threshold maximizes development Dice among 0.35, 0.50, 0.65, 0.80 and 0.90. Checkpoint selection maximizes Dice plus 0.001 times the difference between accepted positive and empty windows minus 0.01 times verification cross-entropy. The paired (local) and whole-photo (local) locks retain each seed's chosen checkpoint. [Scoring](evaluate.py) chooses the arm with the largest sum of the three selected development objectives and requires two of three seed votes per pixel. The evaluation lock (local) records the choice before scoring.

## Independent small-lesion pathway

Up to eight contrast peaks per image are selected on a preview with a maximum long side of 512. Ranking uses local red-green and brightness differences with a green neighbourhood weight. The fallback is the photo centre if there are no peaks. The network sees the source-resolution crop and wider context views. The old eight-cell photo gate is never consulted for candidate generation. Candidate masks must contain a component of at least four native pixels including at least two inside the central 24-pixel square. The selected component must occupy 1–511 pixels projected to the 512 grid.

For photo screening (local), any qualifying candidate adds an alert independently. Screen summaries (local) report standalone and additive alerts by model. A standalone candidate may duplicate a previous alert. For the [mask benchmark](benchmark.csv), a component touching the pre-existing Joint_veto mask is skipped separately on each grid. Joint_veto comes from round 17's saved extra_veto outputs. The mask and photo comparisons are separate. Neither path removes a previous photo alert. Baseline sensitivity retention here follows from the additive design.

Candidate evidence (local), target changes (local), per-image counts (local) and unmatched predictions (local) preserve object-level identities. Matching uses 8-connectivity, maximum-total-IoU one-to-one assignment and an IoU cutoff of 0.50. The summaries use the blast subset as in round 17. Brown spot rows remain in the per-image table. Unmatched predictions can include genuine but incompletely annotated marks. Leave-one-photo-out recounts (local) omit one tiny-bearing photo at a time from the fixed predictions. They are sensitivity checks without refitting.

## Replay

From the project root, using the existing CPU environment, execute the scripts in sequence. Rerunning replaces the trial files. The original sources and operational weights remain unchanged.

```powershell
$python = 'PostTraining/.venv/Scripts/python.exe'
& $python -B Outputs/31_Encoder_Trial/trial.py
& $python -B Outputs/31_Encoder_Trial/whole.py
& $python -B Outputs/31_Encoder_Trial/evaluate.py
& $python -B Outputs/31_Encoder_Trial/dense.py
& $python -B Outputs/31_Encoder_Trial/development.py
& $python -B Outputs/31_Encoder_Trial/overlay.py
& $python -B Outputs/31_Encoder_Trial/audit.py coverage verify
```

The scorer checks every screen photo's decoded RGB hash and repeats the first eight benchmark photos with IDs replaced by a constant. It requires identical scores and candidate masks. The predictor consumes pixels only. The [audit](audit.py) checks threshold selections, weights, target counts, added flags and unmatched counts against the exported tables. Output hashes (local) describe this run.

