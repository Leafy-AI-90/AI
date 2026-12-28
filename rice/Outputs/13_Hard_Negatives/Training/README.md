# Round 13 • Multi-epoch hard-negative training

**Default inference** reads the release decision (local). Without a decision it falls back to A filtered. The safetensors in this folder are experimental. Checkpoint selection by development alone does not authorize deployment.

## Run from Leafy AI in PowerShell

```powershell
.\Outputs\13_Hard_Negatives\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\new-mask.png"
```

Supply an existing photograph and an unused PNG path. The returned JSON reports the model, operating rule, output mask area, largest connected region on the 128 grid and the eight-pixel alert. Default output is a 512 × 512 binary mask. Use `-Grid 128` for the historical grid. Native decoding honors EXIF. `-Decode screen` uses the historical JPEG draft decoder for reproducing the image screen. Results can differ between decoders.

**Explicit comparisons** require both `-Model` and `-Mode`. Choose A with filtered or raw. HN and control use their dev-selected snapshots. HN8 and control8 run epoch 8 as a diagnostic. For these four experiments the available modes are raw, filtered, verify, context and two_cue. Only HN verify was the primary challenger. [Protocol](protocol.md) defines all conditions. [Independent benchmark](../Benchmark/) contains the paired comparisons.

## What changed

The pretrained 512 SegFormer B0 encoder stayed fixed. AdamW trained all 26,896 parameters of its Pyramid segmentation decoder. Two matched runs differed in the pixel weighting of their negative losses. Each completed eight passes of 391 training photos, 264 updates and 3,128 photo exposures. The dev-selected weights come from an earlier epoch in each run. Training used six CPU threads and no GPU. The timed loops and reload checks took 119.73 seconds for HN and 129.90 seconds for control, excluding initial feature extraction and final training-set predictions.

| Raw network | Epoch | Dev blast IoU | Dev brown overlap | Prior dev targets still touched | Healthy train alerts | Approved train alerts |
|---|---:|---:|---:|---:|---:|---:|
| Frozen A | — | 52.84% | 1.276% | 57/57 | 31/132 | 93/95 |
| HN | 1 | 51.92% | 0.824% | 56/57 | 16/132 | 90/95 |
| Uniform control | 7 | 52.91% | 1.256% | 57/57 | 30/132 | 93/95 |

These training alerts are in-sample and use raw probability maps. A target touch in development means any overlap. The independent benchmark uses one-to-one region matching and a stricter IoU criterion. Raw HN reduced both false alerts and positive alerts in training. Its lower dev overlap with brown-spot pixels came with lower blast IoU.

Positive supervision balanced 730 components, including 80 with area at most 64 pixels on the 512 grid. The 95 partial images contribute only approved target and clear pixels. Every epoch mined the most confusing 1% of trusted negative pixels per healthy or brown-spot photo. Mining uses both teacher and current student confidence. The control applies uniform negative weighting to the same photos. Both use one-sided retention on confirmed positives.

## File guide

| Location | Contents |
|---|---|
| [fit_cache.py](fit_cache.py), [mine.py](mine.py) | Construct frozen features and fit both decoders |
| [protocol.md](protocol.md), [verification.py](verification.py) | Loss design, model selection and image-only decision rules |
| [live.py](live.py), [predict.ps1](predict.ps1) | Predictor and PowerShell launcher |
| locked.json (local), model.safetensors | HN dev selection, parameter deltas and hash |
| control/locked.json (local), control/model.safetensors | Uniform dev selection, parameter deltas and hash |
| epochs/ (local), control/epochs/ (local) | Eight complete encoder-plus-decoder snapshots each |
| logs/ (local), control/logs/ (local) | Development history, row-level exposures and raw training alerts |
| logs/mining.csv (local), logs/components.csv (local) | Mined counts, peak coordinates, losses and positive component statistics |
| [check.py](check.py), logs/integrity.json (local) | Hash and exposure checks, two-photo inference and timings |
| cache/ (local) | Approximately 4 GB of rebuildable training and dev tensors, manifests, masks and probabilities |

The predictor needs the existing Leafy AI project with its local Python environment and prior code, A and context weights. It does not read the training cache. Each raw run evaluates one network. A filtered evaluates two. HN verify evaluates three. The two native training-photo checks at grid 512 took 0.49–0.53 s per A filtered prediction and 0.77–0.99 s per HN verify prediction including checkpoint loading, excluding Python startup. These are smoke tests on this computer.

## Reproduction

Use a fresh copy of the project with an empty round-13 Training output area containing just the Python and PowerShell source files. Preserve all earlier rounds. The fitting script refuses to replace a locked model. The feature writer creates fresh arrays.

```powershell
$py = ".\PostTraining\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps;$pwd\Outputs\06_Code"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$run = ".\Outputs\13_Hard_Negatives\Training"
& $py "$run\fit_cache.py"
& $py "$run\mine.py"
& $py "$run\check.py"
```

For existing files run only the final check command after setting the environment. The integrity check reproduced all six native 512 raw masks for two training photos and three model selections exactly against the stored probability maps. It also verified all 16 snapshot hashes, identical ordered exposures across arms, 1,800 negative-mining records, both epoch-8 predictor paths and the subset property of verification masks on both grids.
