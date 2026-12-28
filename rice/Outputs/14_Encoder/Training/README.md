# Round 14 • Encoder fine-tuning and healthy-image augmentation

Use [the independent comparison](../Benchmark/) for measured accuracy. The selection file (local) controls default deployment. A checkpoint in a training folder is an experimental model, even if it was the strongest development checkpoint in its arm.

## Predict from the Leafy AI project root

```powershell
.\Outputs\14_Encoder\Training\predict.ps1 -Image ".\leaf.jpg" -Output ".\new-mask.png"
```

Supply an existing photograph and an unused output filename. The binary PNG is 512 × 512 by default. The command prints JSON with the chosen model, rule, mask area, largest connected area at 128 and the eight-pixel alert. Specify `-Grid 128` to output the historical mask instead. Native decoding applies EXIF orientation. `-Decode screen` reproduces historical draft JPEG decoding. Inputs can differ between these decoders.

The launcher uses the project Python environment and prior models. The only default selections permitted are A filtered and FT dual. Without the selection file it falls back to A filtered. For explicit diagnostics supply both `-Model` and `-Mode`. Modes for student models are raw, filtered, suppress, recover and dual. A supports raw and filtered.

## Model map

| Model | Training photos | Completed epochs | Encoder | Folder |
|---|---:|---:|---|---|
| A | Historical | Prior run | Baseline | A (local) |
| FT | 445 | 3 | All four stages trained | [Primary](./) |
| control | 445 | 3 | Frozen | Matched control (local) |
| FTplus | 477 | 1 additional | All four stages trained | Continuation (local) |
| controlplus | 477 | 1 additional | Frozen | Matched continuation (local) |

The optimizer updates 3,319,392 encoder parameters plus 26,896 Pyramid decoder parameters in the FT arms. The controls update just the 26,896 decoder parameters. Each primary arm runs 99 optimizer steps. Each continuation starts from its own development-selected primary checkpoint, then runs 33 more updates with a fresh optimizer. Continuations are secondary and include a new data source, another training pass and a new random seed. The comparison with the primary checkpoints cannot isolate which of those changes caused a difference.

## Healthy images behind each checkpoint

The selected primary weights preserve updates only through the chosen epoch. Both continuations start from those weights. The table counts views by actual parameter history. Matched arms share identical input views, so adding these rows together would double count. The first 132 originals and the 54 additional originals both come from the Islam source.

| Checkpoint | Primary epoch retained | All healthy views processed along run | Retained | Discarded | Retained from 132 earlier | Retained from 54 new | Retained from 32 AACS |
|---|---:|---:|---:|---:|---:|---:|---:|
| FT | 2 | 558 | 372 | 186 | 264 | 108 | 0 |
| control | 1 | 558 | 186 | 372 | 132 | 54 | 0 |
| FTplus | 2 | 776 | 590 | 186 | 396 | 162 | 32 |
| controlplus | 1 | 776 | 404 | 372 | 264 | 108 | 32 |

View counts from exposure logs (local) and replay from source files (local) distinguish unique pixel arrays from independently collected images. Primary dev selection produced different retained epochs between the two arms, so the selected comparison combines encoder training and stopping epoch. All three complete epoch snapshots remain available for each primary arm.

## Training evidence

The main set has 71 dense blast positives, 93 marked brown-spot examples, 95 partially annotated blast positives and 186 healthy photos. Healthy inputs include all 132 previous originals plus 54 additional originals from the same source. The secondary run adds 32 AACS field photos for 218 healthy originals. Multiple transformed views of a photo are dependent observations. Unique file hashes do not establish independent leaves or farms.

There are 730 annotated positive components, 415 smaller than 512 pixels on the 512 grid. Smaller components receive more weight and teacher retention applies on known positive areas only. Discrete turns and flips keep the labels pixel-aligned. Healthy augmentations include in-frame crops, gain, gamma, white-balance changes and occasional mild blur. Each healthy view uses a multiple of 90° with an optional horizontal flip, crop side 434–512 scaled back to 512, gain .87–1.13, gamma .88–1.12, independent RGB gains .945–1.055 and a 15% chance of a 3 × 3 mean blur. The project stores per-view parameters and pixel hashes in place of a second photo library. See [protocol](protocol.md) for the exact loss, data, checkpoint scoring and postprocessing rules.

* Primary original manifest (local), primary healthy originals (local) and second-source originals (local).
* Primary development history (local), control history (local), FTplus history (local) and controlplus history (local).
* Every model folder holds settings.json, locked.json, model.safetensors, epochs/ with all snapshots and logs/ with ordered exposure records. The controls share each treatment's input manifest.
* Checks (local) contain synthetic decision checks, parameter changes, exposure comparisons, source replay and predictor smoke tests.
* [Training](refine.py), [secondary continuation](continuation.py), [decision rules](verification.py), [predictor](live.py), [integrity checks](check.py) and [view replay](replay_views.py).

## Reproduce

Run from a copy of the full project with only these source scripts in an empty round-14 Training area. Preserve the original Healthy folder, earlier rounds and the round-13 frozen teacher cache. The training commands refuse to replace a locked primary model.

```powershell
$py = ".\PostTraining\.venv\Scripts\python.exe"
$env:PYTHONPATH = "$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps;$pwd\Outputs\06_Code"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$run = ".\Outputs\14_Encoder\Training"
& $py "$run\refine.py"
& $py "$run\continuation.py" FTplus
& $py "$run\continuation.py" controlplus
& $py "$run\check.py" synthetic FT control FTplus controlplus
& $py "$run\replay_views.py"
& $py "$run\lineage.py"
```

To verify an existing run use the environment setup and just the final three commands. In the original run FTplus starts as soon as FT is locked and can overlap control training. The continuation reads only its own starting checkpoint and previously frozen inputs. Schedule order within each arm is deterministic.
