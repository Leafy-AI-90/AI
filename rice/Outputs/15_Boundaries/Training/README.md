# Round 15 • Lesion-boundary training

[Independent comparison](../Benchmark/) · [Spatial rules](../Refinement/) · [Training protocol](protocol.md) · Verification (local)

The model in this folder is **B**, a second segmentation head with the unchanged A encoder. Its role in the joint pipeline is to supply a second confidence map. The raw network alone has a measurable development tradeoff.

## Predict from the Leafy AI project root

```powershell
.\Outputs\15_Boundaries\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\new-mask.png"
```

Use an existing photograph and unused PNG output path. Default deployment reads the parent folder's selected.json. Only A filtered and B joint qualify. A filtered is the fallback before selection. Output is a binary 512 × 512 mask and JSON with model, mode, pixel area and eight-connected alert at 128. Use `-Grid 128` to output the historical mask. Native decoding applies EXIF rotation. `-Decode screen` uses the historical draft JPEG decoder and may produce different results.

For an explicit experiment pass `-Model B -Mode joint` or `-Model A -Mode filtered`. Both models support raw, filtered, bridge, edges, recover, full, suppress, joint and free. B also supports protected, which uses the previous round's dual rule. [live.py](live.py) loads hash-verified weights. The project environment, A checkpoint, 256 context checkpoint and earlier shared code are required. No training caches are needed for prediction.

## Development findings

The 477 distinct file records include 71 densely annotated blast photos, 93 marked brown-spot photos, 95 partially annotated positives and 218 healthy views. Healthy sources include 186 Islam and 32 AACS photos. Different file hashes can still represent repeated views of a leaf. Each epoch sees exactly one full-frame view of every file. The model uses cached encoder features, with head dropout during training.

The six complete passes took 160.6 s including development checks and reloading, excluding prior cache creation. The 86 extra healthy feature maps took 10.6 s to compute. All 26,896 Pyramid parameters were trainable. The selected checkpoint changed all 23 decoder tensors. Encoder tensors are identical across all six snapshots and A.

The fixed combined score selected epoch five. It retains 165 of 198 updates, 2,385 of 2,862 exposures and 1,090 of 1,308 healthy exposures. The final pass did not enter the selected weights.

| Raw development measure | A | Selected B |
|---|---:|---:|
| Contour F1, two-pixel eight-neighbor tolerance | 43.68% | 43.19% |
| Native mask IoU | 52.66% | 52.66% |
| Marked brown overlap | 1.33% | 1.76% |
| Excess split fragments touching reference lesions | 149 | 112 |
| Small reference matches | 9/22 | 9/22 |
| Blast photo alerts | 13/13 | 13/13 |

Lower split excess drove the selection. Raw contour F1 worsened, and annotated brown overlap increased. The independent comparison uses a different contour tolerance and compares complete postprocessed pipelines. History (local) contains all development checkpoints and exact numbers.

## Evidence and checks

* Input roster (local), healthy sources (local), exposures (local) and mining log (local) document the full schedule. Ranking for each healthy view uses the frozen teacher and the current student.
* Supervision counts (local) cover 730 positive components, including 415 small and 80 tiny. Dense inputs contributed 197,103 inner-band pixels, 217,638 outer-band pixels and 2,403 thin-detail pixels. These categories can overlap. None of the 95 partial photos contributed boundary bands or thin masks.
* Settings (local), selected checkpoint lock (local), parameter differences (local) and all snapshots (local) record the experiment.
* Integrity checks (local) verified all six snapshot hashes, per-epoch coverage, training-only negative exposure and exact binary-mask agreement with the live B joint predictor on three training photos at both output grids. The largest raw probability difference was 0.00000191. This is an implementation check only.

## Reproduction

From a fresh copy of the project, preserve the earlier rounds, round-13 cache, round-14 training manifests and round-15 Refinement folder. Keep only the source files in the new Training folder. Existing locked weights are protected from replacement by the trainer.

```powershell
$py = ".\PostTraining\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps;$pwd\Outputs\06_Code"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$run = ".\Outputs\15_Boundaries\Training"
& $py "$run\prepare.py"
& $py "$run\boundary.py"
& $py "$run\check.py"
```

For an existing run use only the environment setup and check.py. Re-run the live checks after changes to the spatial rules.
