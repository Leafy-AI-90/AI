# What the current samples establish

**Three separate limitations affect the result.** The historical photo screen and the default predictor can disagree on the same JPEG. The selected model saw few tiny marked regions and had none in its development set. The largest misses respond strongly to how the image is resized, while a global change loses earlier small matches. These are diagnostics on reused data. The selected pipeline and earlier results remain unchanged.

## Decoder parity

Both [A_filtered](../../15_Boundaries/Training/live.py) and [combined](../../15_Boundaries/Independent/candidate.py) use the [same loader](../../11_Suppression/Engine/infer.py). The 894-photo screen uses JPEG draft decoding at a requested 480 × 480 and ignores EXIF orientation. The default loads full RGB with EXIF orientation applied. Both then resize to square neural inputs using bicubic sampling. Use `-Decode screen` on either [selected](../../15_Boundaries/Training/predict.ps1) or [research](../../15_Boundaries/Independent/predict.ps1) prediction script to reproduce the historical inputs. Omit that option for native deployment.

| Flags by source label | Historical screen | Default decoder | Lost | Gained |
|---|---:|---:|---:|---:|
| A and combined, blast | 452/474 | 451/474 | 3 | 2 |
| A, healthy | 115/420 | 114/420 | 3 | 2 |
| Combined, healthy | 113/420 | 111/420 | 4 | 2 |

Rifat0152, Rifat0288 and Rifat0418 lost blast flags. Rifat0226 and Rifat0295 gained them. Within each decoder, both models flag exactly the same blast IDs. Both veto Healthy0058 and Healthy0238 in combined mode. Default decoding also vetoes Healthy0541, whose largest filtered A component falls from 69 to 40 pixels.

The audit checked all A photo labels, areas, largest components and flags across both historical runs. It replayed 63 historical cases including every near-cutoff A case (5–10 pixels), rotation and changed veto. It recomputed the 700 reduced JPEGs with full decoding and verified byte-identical RGB for the remaining 194. Ten reduced photos also had EXIF rotation. None changed flag. Every changed flag was on an orientation-1 JPEG. The unmodified single-photo predictors confirmed all 13 changed or vetoed photos in both modes. Totals (local) · Changes (local) · Single-photo checks (local) · All decisions (local)

## Geometry and labels

The 30 positive mask pairs comprise 16 RiceSeg, nine PS and five RB. Seven photos have aspect ratio ≥3. No positive in A training or development met that condition. All 48 benchmark photos have matched image and mask dimensions and no EXIF rotation. Visual inspection of PS75 and PS80 (local) showed no clear inversion or displacement. PS75 includes pale margins. PS80 groups a broad yellow area around several darker spots. The [partial tracing instructions](../../08_Small_Lesions/README.md) exclude diffuse halos. Different annotation scope is plausible. This inspection cannot prove a labeling error or a biological diagnosis.

PS75 (144 × 438) and PS80 (534 × 107) account for 159,997 of 305,843 missed A_filtered pixels at 512 (52.3%). Before any filter, only one and three pixels respectively pass 0.90. Both filtered masks are empty and the [spatial rule](../../15_Boundaries/Independent/Spatial/spatial.py) returns an empty base unchanged.

**One exploratory test** kept raw A, 512 inputs and 0.90 fixed. It fit the longer axis to 512, centered the photo on ImageNet-mean padding, cropped the probability map and bilinearly projected it back to the same evaluation grid before thresholding. This jointly changes shape distortion, scale, padding and interpolation. It isolates no single cause.

| Raw A, 30 blast masks | Normal square | Preserve aspect |
|---|---:|---:|
| Pooled IoU | 30.62% | 39.19% |
| False-positive pixels | 27,189 | 39,055 |
| Small matches | 20/133 | 15/133 |
| Tiny matches | 1/67 | 0/67 |
| PS75 true-positive pixels | 1 | 14,839 |
| PS80 true-positive pixels | 3 | 15,558 |

All 16 square controls reproduced exactly at threshold. Seven small IDs were lost and two gained. On the seven narrow photos IoU rose from 7.89% to 21.51%, while strict matches fell from 15 to 6 of 54. PS75 gained one match. PS80 still had none. This test used only raw positive-mask predictions. It cannot establish healthy-alert behavior or justify deployment. Summary (local) · Per photo (local) · Paired small IDs (local)

## What trained each component

- **Selected A and context.** Both [reviewed models](../../09_Reviewed/README.md) started from run02. Both selected epoch 3 of 4, with 720 exposures to 240 photos. The 71 dense masks (47 RiceSeg, 24 PS) supplied weighted BCE and Dice. The 93 RiceSeg brown-spot images supplied a 0.12 marked-negative penalty. No whole healthy photos entered either run. The 76 accepted partials (33 Bangladesh, 32 Hasan, 11 Rifat) supplied 0.025 times per-photo positive and clear losses. Only 68,926 marked plus 59,361 clear pixels at 512 were supervised across those photos, 0.64% of their total area. Unknown pixels were excluded. The coefficient and area percentage describe different quantities.
- **Why 76 versus 95.** The earlier weak All95 was a comparator. Nineteen revisions were pending, and four photos used their originally accepted contours. [Round 2](../../10_Round2/README.md) kept 72 identical mask hashes, revised four and added 19. The updated raw model lost prior detections. The selected guard retained the older 512 weights and 256 context. Subsequent [glare and debris rules](../../11_Suppression/README.md) used the reused screen for development. This is separate from training the two networks.
- **Later experiments.** [Augmentation E](../../12_Augmentation/Training/README.md) and [hard-negative training](../../13_Hard_Negatives/Training/README.md) used 132 healthy photos. [Encoder fine-tuning](../../14_Encoder/Training/README.md) used 186, extended to 218. Those checkpoints did not replace A.
- **Optional combined.** [Boundary B](../../15_Boundaries/Training/protocol.md) retained A's frozen encoder. Its new decoder trained on 71 dense, 95 partial, 93 marked brown and 218 healthy images, optimizing contours, thin regions, component recall, retention and negative losses. Epoch 5 of 6 supplied a secondary map to the spatial rule, which preserves the 128 alert. The [separate veto](../../15_Boundaries/Independent/Healthy/README.md) uses A and image texture, with 315 marked positive and 133 healthy candidate regions from the training roster. No brown samples entered that forest. No development blast alerts qualified for its veto. The evidence for protecting weak alerts is limited.

### Why high photo sensitivity coexists with misses

A's [training code](../../09_Reviewed/Training/reviewed.py) used quarter-turns, flips, channel jitter and contrast jitter. Selection used raw 128 pooled IoU minus half the marked brown overlap. Its 13 RiceSeg blast and 17 brown development photos supplied no healthy negatives or tiny positives. At 512 there were 22 small references among 65 total, at 128 there were 21 among 64. Small means <512 pixels at 512 or <32 at 128. Tiny means ≤64 or ≤4, respectively.

The 48 tiny components in A's dense training targets occupy 1,990 of 827,104 positive pixels (0.24%). A's 76 partial masks contribute one more tiny component. The evaluation masks have 67 tiny among 239 components. At 128, nearest resampling drops 17 source components (14 on PS78), splits one and produces three merged groups, leaving 220 components. At 512 all 239 survive individually. Source and grid counts (local)

The [128 projection](../../10_Round2/Code/policy.py) averages the central four samples of each 4 × 4 block before applying 0.90. A photo alert requires at least eight connected filtered pixels at 128, even for a 512 output. An isolated exact prediction of any of the 65 references below eight pixels at 128 cannot alone trigger an alert. Both predictors flag 28 of 30 masked blast photos. Only 21 have any one-to-one IoU ≥0.50 match at each grid. The separate 894 Rifat labels support photo counts only. The 18 masked brown competitors measure confusion on marked tissue. Photo and localization counts (local)

## Controlled follow-up using existing photos

A paired training test would keep A initialization, update counts, original full-frame supervision, healthy and brown sources, sampling order and seed fixed. Add one auxiliary view per original in both arms. The control repeats square resizing. The treatment uses centered aspect-preserving padding with identical image, label and validity transforms. Exclude padding from loss and record disappearing tiny IDs. Preserve original views in both arms. Score by unchanged native decoding and retain historical screen replay separately. Lock settings before scoring. Track each lost and gained match, contour overlap, merges, healthy flags and blast IDs. A training-side group split containing tiny and healthy examples can guide comparisons, subject to inherited exposure in A. Existing benchmark reuse limits generalization claims.

## Reproduction

From the project root, using the local archive and existing environment. Only this folder's audit CSVs are regenerated.

~~~powershell
$env:PYTHONPATH="$PWD\RicePilot\Training;$PWD\RicePilot\Training\.deps"
$env:OPENBLAS_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
foreach ($step in 'labels','decode','summarize','confirm','aspect') {
    & .\PostTraining\.venv\Scripts\python.exe -B -u ".\Outputs\16_Diagnosis\Audit\$step.py"
    if ($LASTEXITCODE -ne 0) { throw $step }
}
~~~

