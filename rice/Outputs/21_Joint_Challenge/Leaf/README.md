# Leaf boundary counterfactual

Frozen SHA-256 for leaf.py is in leaf.sha256. This is an opt-in experiment. Call assess(im,a) only for an existing Joint_veto alert. im is EXIF-oriented RGB and a is the aligned 512 square sigmoid map from frozen arm A. The optional remaining arguments are unused. True veto clears both grids. No changed photograph or mask geometry is returned. Keep the original decision and masks otherwise. No training, source IDs, camera metadata, external samples or model selection at inference.

## Mechanism

At 512 square, scan both axes for individual green runs with neutral flanks. Track pairs of margins with bounded displacement and width change over at least 25 observations at four-pixel pitch. On each frame side, search for a 17-pixel uninterrupted bright neutral gap after an exterior strip. Fit its boundary by slope and intercept voting and least squares with at least 64 inliers. Only rays with their own observed gap and fitted depth agreement may be edited. A preliminary version interpolated across missing rays. I removed that interpolation because it could cut across a touching leaf. Only the stricter rule is locked.

Require 90% of A's .90 core on that exterior or within 15 steps through neutral paper, with at least 40% directly exterior. Protect pigmented or locally green exterior support, any remaining interior connected core of at least 48 pixels, and ambiguous blade geometry after the proposed cut. Extend nearby neutral paper from the nearest center of a 5 by 5 donor patch. Rerun unmodified A once. Clear the alert only if its peak on changed core pixels falls below .50 and the raw .90 prediction no longer alerts on the projected 128 grid. This intervention tests dependence on the exterior, without proving what material was there.

## Development evidence

Only fit and dev roster entries from 17_Multiscale were used. dev.py uses the upstream training and original dev readers, cached A and C maps and the upstream alert gates. audit.csv includes every retained Joint_veto alert. These are design data, including dev, with no independent safety estimate.

| Split | Kind | Retained alerts | Eligible | Cleared |
|---|---|---:|---:|---:|
| Fit | Blast | 68 | 0 | 0 |
| Fit | approved positive | 93 | 0 | 0 |
| Fit | Brownspot | 4 | 0 | 0 |
| Fit | Healthy | 7 | 0 | 0 |
| Dev | Blast | 15 | 0 | 0 |
| Dev | Brownspot | 2 | 0 | 0 |
| Dev | Healthy | 2 | 1 | 1 |

**No eligible positive. Safety on eligible positive cases is untested.** Of 176 retained positive alerts, 167 lacked paired margins, including all 83 Blast and 84 approved. The other nine approved cases lacked a sustained backdrop edge. The healthy abstentions were three lacking paired margins, two with mixed or interior evidence and three with independent interior components. The rule is intentionally narrow. Field scenes, glare, yellow or severed blades, partial framing and material resembling a paper boundary are important limitations. A diseased blade clipped against the frame could be mistaken for exterior clutter. No manually labeled foreground mask verifies blade preservation.

## Paired diagnostic after freezing

effect.py separately replays the original and proposed exterior replacement for every retained alert with a fitted edge and donor pixels, including rejected cuts. interventions.csv contains 38 pairs, 32 positive and six healthy. Only row 355 was eligible. It changed 6,209 pixels, zero satisfying the green proxy. Its original .90 core shrank from 2,816 pixels to 55. The peak on edited core pixels fell from .99994 to .05860 and the raw 128 alert disappeared. The healthy target array is empty by construction.

Without the paired margin guard, the diagnostic would replace 320 and 241 marked lesion pixels on fit Blast rows 2 and 78. Even their edited peaks fell from .984 to .099 and .986 to .074. Both retained a raw alert elsewhere. Model collapse at the edited site alone is therefore unsafe. Rejected cuts are diagnostic only.

## Replay from workspace root

```powershell
$env:PYTHONPATH="RicePilot/Training;RicePilot/Training/.deps;Outputs/17_Multiscale/Fusion"
$env:HF_HUB_OFFLINE="1"
$env:OPENBLAS_NUM_THREADS="1"
$env:OMP_NUM_THREADS="2"
PostTraining/.venv/Scripts/python.exe -B Outputs/21_Joint_Challenge/Leaf/dev.py
PostTraining/.venv/Scripts/python.exe -B Outputs/21_Joint_Challenge/Leaf/effect.py
```

Requires the original local handoff archive, approved fit/dev images, original upstream caches and frozen weights. Replay overwrites the two diagnostic CSV files.
