# Context verifier

**Rejected.** The locked candidate removed two of eleven reserved confirmed false alarms but suppressed two previous Blast detections and three protected review photos. The default detector is unchanged.

## Paired results

Each count is the number of photos with an alert. The baseline is the frozen joint_veto. The candidate appears as vetted in the CSV exports. Only the first row measures the reserved false alarm reduction.

| Photo group | Photos | Baseline | Candidate |
| --- | ---: | ---: | ---: |
| Reserved confirmed false alarms | 11 | 11 | 9 |
| Screen Blast | 474 | 451 | 449 |
| Benchmark Blast | 30 | 28 | 28 |
| Archive Blast | 17 | 17 | 17 |
| Archive healthy | 11 | 3 | 3 |
| Benchmark brown spot | 18 | 1 | 1 |
| Reserved hold, mixed and rejected FP decisions | 15 | 15 | 13 |
| Excluded hold, mixed and rejected FP decisions | 55 | 55 | 54 |
| Excluded confirmed negative | 1 | 1 | 1 |
| Previously quiet screen photos | 312 | 0 | 0 |
| Training negatives | 26 | 26 | 22 |

Healthy0313 and Healthy0458 were the confirmed reserved improvements. Rifat0166 and Rifat0198 were lost Blast alerts. Healthy0312 had a rejected false-positive decision. Healthy0527 and Healthy0576 included unresolved regions. Their removals do not count as improvements. The learned score on Rifat0198 was below both confirmed improvements, so a stricter single cutoff cannot preserve that alert while retaining either gain.

All benchmark masks were unchanged. Matched counts at 128 were 80/220 overall, 39/116 small and 7/52 tiny. At 512 they were 73/239 overall, 33/133 small and 6/67 tiny. These are benchmark matches, separate from the photo-level screen.

## Training and limitations

The 46 approved negative regions came only from the 26 photos in ../Split/train.csv. The positive pool came from 164 annotated fit photos. Of those, 159 had at least one triggering proposal overlapping a marked lesion at a high-confidence pixel. There were 423 such proposals, including 137 overlapping small and 19 overlapping tiny annotations. Unmatched proposals received no positive or negative assignment.

The verifier compares the frozen 512 A map with aligned 256 context probabilities inside each triggering component and in its immediate surroundings. It measures agreement, local overlap, smoothed red minus green contrast and chroma. Large responses, strong context support and pronounced warm pigment protect a photo. All active components must be eligible and score below the threshold before the verifier clears a photo.

PyTorch trained a weighted, regularized logistic model for 150 CPU epochs with nonnegative weights on the seven context features. The loss went from 0.6931 to 0.2411. Grouped five-fold predictions and full-fit scores were computed entirely on the training data. The cutoff advanced to the cap of 0.45 because the training target of five cleared photos was never reached. The guards protected every matched positive training proposal. Some underlying models had already seen fit photos. This limits the evidence for generalization from training and cross-validation. The score is uncalibrated. The lock preceded evaluation, and no parameters were changed after scoring.

## Reproduction

Use the project environment, historical fit caches and local Rice_handoff.zip. To retrain, copy only the scripts to a fresh sibling directory and run these commands there. Preparation generates a disposable fit.npz. The locked directory blocks refitting.

```powershell
./run.ps1 prepare
./run.ps1 fit_context
./run.ps1 score
```

The callable predict_context.predict(im, n) takes EXIF-oriented RGB and grid 128 or 512. This research command requires a new PNG path.

```powershell
./run.ps1 predict -Image '../../02_Sources/JournalData/Rifat/Healthy/HL_98.jpg' -Output 'check.png' -Grid 512
```

The native inference smoke test cleared the known training negative Healthy0098 with score 0.01654 and zero output pixels. See locked.json and scored.json for hashes, changes.csv for every changed alert, and retention.csv for benchmark lesion matches.
