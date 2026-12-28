# Augmentation study | How to reproduce a prediction

The [runner](predict.ps1) uses the existing CPU PyTorch environment. From the Leafy AI folder, run the following with a new PNG destination.

```powershell
.\Outputs\12_Augmentation\Training\predict.ps1 -Image '.\Outputs\02_Sources\JournalData\Rifat\Rice Blast\RB_166.jpg' -Output '.\Outputs\12_Augmentation\example.png' -Grid 512 -Decode screen
```

The default reads the selected pipeline (local). Without a selection file it explicitly reports fallback to A filtered. To reproduce an experiment pass both -Model and -Mode. Models A, B, C, D, E and legacy correspond to the folders here. Modes raw, filtered, rgb, context, both and either follow the [frozen decision rules](../Benchmark/decision.py). The four latter modes preserve the incumbent model's mask unless a new model and the specified extra evidence support rejecting the frame. These four modes cannot recover additional lesions. The raw and filtered modes use the trial model's own mask.

The regular default native decode reads the full photo with EXIF orientation handling. The screen mode uses the prior JPEG draft decode toward 480 square, matching the benchmark screening pipeline. A different decode may change predictions. The requested 128 or 512 square PNG shows candidate pixels in white. Every alert uses the same threshold of eight connected pixels on the 128 grid, regardless of output grid.

Both [live.py](live.py) and [study.py](study.py) use the earlier project modules in place. Keep the local Python virtual environment at PostTraining/.venv, RicePilot/Training with .deps, and Outputs 06 through 11 in place. The packaged 512 checkpoints carry both the encoder and decoder. Filtered modes also rely on the frozen prior 256 model. Only local dependencies and files are used.

## Experimental control

A reproduces the locked 09_Reviewed res512 checkpoint, verified by SHA-256 and the original development IoU. Every continuation starts independently at those exact weights. The 71 densely supervised blast, 93 competing brown-spot and 95 approved partial examples are the same 259 distinct IDs in each continuation. The two possible related Hasan views are half weighted. All former unreviewed pixels on partial images are ignored.

Every continuation uses one complete shuffled pass, seed 123, 33 AdamW updates with seven or eight base IDs each. Peak learning rates are 0.000002 for the encoder and 0.00002 for the decoder, decayed by cosine to 0.0000002. The encoder has stochastic layers disabled but receives gradients. The decoder trains with dropout, reset to a shared per-update seed. Every run uses fixed 512 inputs and 0.90 probability cutoff. The same 30 development examples are scored at the end for a check, without selecting a favorable epoch or tuning the threshold. Each checkpoint is reloaded, the development score reproduced and a query matrix checked for changes in each encoder stage.

| Run | Training intervention |
|---|---|
| A | No changes. Incumbent 512 model. |
| legacy | Matched extra pass using right-angle rotation, flips, mild contrast and RGB gains. |
| B | Continuous random rotation, one reflection axis, 85–115% zoom and translation up to 5% of image size on either axis. No colour variation. |
| C | Same transforms as B plus exposure, gamma, contrast and channel gains. |
| D | C plus context-preserving zoom for examples containing a mark below 512 pixels on the 512 grid. |
| E | D plus 132 separate source-labelled healthy examples from the healthy pool (local), four per optimizer update. |

The legacy run controls for a further pass, although B replaces the mild photometric jitter with geometry alone. A versus a continuation also changes the approved foreground coverage and training objective. Compare C with B for photometric jitter, D with C for focused sampling, and E with D for the healthy negative intervention.

## Image and mask integrity

The experiment logs each transformed ID, zoom factor, rotation, normalized centre, photometric parameters, foreground area and valid support. RGB uses bilinear sampling with reflection padding. Binary masks and valid support use nearest sampling on the same grid. Pixels outside the source frame contribute no direct error. The routine switches to a rigid transform if a marked image loses too much foreground or an approved negative patch disappears. The survival check measures total foreground per photo and does not prove that every tiny component survived.

D and E choose the middle eligible connected component by scan order, then shift the crop toward its centre with jitter and 1.45–1.95× magnification. This preserves at least half of the frame span, subject to rotation and border effects. All branches keep scene-level inputs at inference. The crop strategy has no access to target coordinates at prediction.

The original dense foreground loss combines Dice and weighted binary cross-entropy. The brown-spot penalty weight is 0.15. An approved positive/clear loss uses 0.025 times per-photo BCE with the clear contribution weighted 1.25. E adds the gradient from a separate four-photo healthy microbatch before the same optimizer step. Its penalty is 0.25 times the average BCE over the 2,621 highest-error locations per healthy photo, with invalid borders given zero weight. This keeps E's base schedule matched while increasing the images and compute. Healthy labels are photograph-level judgments. Independent plant identity and perfect absence of visible stress cannot be established.

## Audit

Training coverage (local) comes from [audit.py](audit.py). It checks every checkpoint hash, the original start hash, ID order, complete target coverage, schedule and paired geometric or lighting parameters. The final E audit verifies each selected healthy image hash. The run folders contain settings, per-step losses, per-photo exposure logs and verified checkpoints. This single-seed, one-pass study cannot establish an optimal augmentation recipe. The separate benchmark reports performance at fixed operating rules. Its use for choosing a candidate makes the comparison exploratory.

## Target audit and secondary check

Focus audit (local) is an exact replay of training masks using [the sampling grid](focus_audit.py). Across the 97 training photos with a selected target, 96 survived geometry in B/C compared with 97 in D/E. Median target area was 239 px before transformation, 235 px after B/C, and 672 px after D/E. Of 318 other small components in those same images, 312 remained visible in B/C and 211 in D/E. The focus scheme increases the selected object's scale while reducing secondary target coverage. These figures are about training geometry, not detection accuracy.

One [additional hypothesis](paired_protocol.md) is available with -Model E -Mode de. This compares the D and E models on the surviving previous detections. It was defined before E finished training, separately from the original comparisons. The code in [paired.py](paired.py) applies the same frame decision to both grids.


## Final local verification

The selected default is **A filtered**. The verification (local) exercised the default CLI on Rifat0166 and Healthy0134 with the benchmark JPEG decoder. The largest connected regions had 30 and 3 pixels, respectively. The BLAST2_001.jpg output matched the stored 512-square benchmark mask pixel for pixel. All presentation masks require their original coordinate transform when compared to source photos.

The selected pipeline uses two vision networks. On this CPU with four PyTorch threads the warm timing check (local) measured 197.3 ms median, 201.7 ms at the 95th percentile across ten calls after two warm-ups on one reference image. This includes resizing, 512 and 256 model execution, 512 mask filtering and the 128 alert. It excludes image loading, JPEG decode, Python startup and model loading. A single PowerShell invocation includes these extra costs.

The [final exploratory fusion](fusion_protocol.md) was scored separately without changing the selected pipeline. It left 114 healthy-labelled and 449 blast-labelled alerts. It retained all 27 and 23 small target matches but dropped three previous blast flags, failing the retention requirement. Independent output (local) and [scoring program](fusion_score.py).
