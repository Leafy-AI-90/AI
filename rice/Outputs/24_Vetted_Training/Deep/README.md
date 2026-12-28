# Frozen SegFormer feature verifier

**Rejected.** The locked rule cleared two of eleven reserved confirmed false alerts. It also removed three prior Blast alerts and six protected review alerts. No deployment or baseline changes.

| Paired set | Prior alerts | Deep alerts | Removed |
|---|---:|---:|---:|
| Reserved unanimous No lesion | 11 | 9 | 2 |
| Screen Blast | 451 | 448 | 3 |
| Protected hold, mixed or rejected false positives | 70 | 64 | 6 |
| Benchmark, all labels | 29 | 29 | 0 |
| Archive, all labels | 20 | 20 | 0 |
| Excluded unanimous No lesion | 1 | 0 | 1 |
| Training negatives | 26 | 18 | 8 |

Paired replay covered 970 photos, including the 312 previously quiet screen photos that stayed quiet. The two reserved clears were Healthy0313 and Healthy0555. Screen Blast losses were Rifat0198, Rifat0204 and Rifat0696. The matched benchmark lesions stayed at 80 of 220 on the 128 grid and 73 of 239 on the 512 grid. Every previous small and tiny match survived. See summary.csv, changes.csv, retention.csv and scored.json. The vetted column in the shared scoring format denotes this rejected candidate.

## Method and limitations

The frozen A SegFormer B0 encoder supplies four stages with 32, 64, 160 and 256 channels. The head receives the area-weighted local mean over each 128-grid alert region and the image mean of each stage. A weighted ridge regression fits these 1,024 features. Each class gets equal mass. Within class, each photo gets equal mass. No photo ID, metadata, or review status enters prediction.

Fit used 46 reviewed negative regions on the 26 photos from Split/train.csv, plus 423 positive alert regions overlapping annotated high-confidence support. The remaining 199 proposals on fit-positive images were excluded from the regression and retained in the photo protection check. Of 164 fit-positive images, 161 triggered. All 161 were automatically retained because high-confidence area exceeded 1,024 pixels or context peaked at 0.90 or above. This left no eligible fit positive to bound the decision threshold empirically. The five grouped folds re-fit the ridge head only. The frozen encoder had previously seen the fit positives.

For eligible prior alerts, all regions must score below the locked threshold of 0.0855357309947039. Scores are unrestricted ridge outputs. Calibrating on 16 eligible fit negatives yielded two grouped out-of-fold clears and eight refit clears across all 26 fit negatives. These are calibration outcomes. The separately scored reserved set controlled the rejection decision. No retuning followed the replay.

## Reproduction

In PowerShell from this directory, ./run.ps1 -Action score replays the locked model using project caches. ./run.ps1 -Action predict -Photo image.jpg -Mask new.png -Grid 128 runs a single native image. The prediction check on Healthy0239 returned 0.02771295 and cleared its alert. The 512 grid is also supported.

For a fresh fit, copy the Python scripts and run.ps1 into a new sibling directory and run ./run.ps1 -Action fit from that directory. The wrapper uses the project Python environment, local model files, Outputs/13_Hard_Negatives/Training/cache, earlier fit caches, approved source images and the original Rice_handoff.zip in Downloads. The generated fit.npz is disposable after extraction. For ridge-only reproduction, copy features.npy and samples.csv along with the scripts and use the wrapper's Python environment to run fit_head.py. The model and source digests in locked.json were fixed before scoring.

