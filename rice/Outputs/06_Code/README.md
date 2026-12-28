# Running the study locally

The project is at **Documents → ChatGPT → Leafy AI**. Run the commands below in PowerShell from that directory. The runner uses PostTraining/.venv for Python, RicePilot/Training/.deps for the pinned packages and the existing RicePilot/Training modules for the original archive loader, evaluation, weights and model configuration. Versions (local) are pinned. No online inference or upload is involved.

## Predict on one picture

```powershell
.\Outputs\06_Code\run.ps1 -Task infer -Model encoder -Image '.\Outputs\03_Annotations\Rifat\images\Rifat0001_crop.png' -Output '.\Outputs\07_Previews\example.png'
```

The example is a traced training crop. The command tests loading and inference only. The output must be a fresh path. The white areas in the 128-square PNG are predicted candidate pixels. The input is resized to a square as in the previous study. Use the same coordinate transform to compare to an original. No visual output should be interpreted as a confirmed diagnosis.

The standalone inference script uses core/net.py, core/data.py, core/backbone/config.json, the selected model folder and the dependencies listed here. It verifies the checkpoint hash before loading. Valid model names are previous, head_only, encoder, with_annotations and all95.

## Reproduce

```powershell
.\Outputs\06_Code\run.ps1 -Task audit
.\Outputs\06_Code\run.ps1 -Task benchmark
.\Outputs\06_Code\run.ps1 -Task photo_screen
```

Audit verifies the saved predictions and rewrites derived checks and comparison sheets. Benchmark scores all locked models and rewrites the original comparison tables and arrays. Photo screen evaluates the additional images. These commands use the current Downloads/Rice_handoff.zip, its archive digest and the local original run02. The prior code and weights are unchanged. A fresh experiment can be reproduced by copying Outputs to a sibling directory with the same numbered folders and inputs, retaining the previous folder only under 04_Models and running run.ps1 with -Task train in that copy before the other commands. The training code refuses to overwrite existing runs. The original seed and schedules are fixed. Numerical results can differ across CPU and library versions.

## File conventions

- train.py trains each variant and reopens the saved weights to verify the selection. Checkpoint history records the development score and encoder weight changes. The first three variants used the default first eligible epoch of 1. The first partial run used weight 0.10. The last run records the alternate settings explicitly.
- inject.py reads three different annotation formats. Only positive pixels and locally reviewed negatives enter the additional loss. The journal figures have a different ignore code and are excluded entirely. Checkpoint coverage records actual partial exposures through the selected epoch.
- benchmark.py and photo_screen.py reproduce two separate comparisons. The latter shares the identical frozen encoder features between previous and head_only. The source thumbnails used here are for duplicate screening. They are never training masks.
- sheet.py, rifat.py and traces.py are authoring utilities. The last two recreate Rifat crops and annotations from the original data. more.py and pair_sethy.py produced review sheets for the already indexed pairs. The preliminary BLAST1 contact sheet is for duplicate inspection only. No Sethy expansion was used. Review scripts are destructive to their own derived previews if rerun.
- Source-specific scripts and decisions are stored with their labels under 03_Annotations. Credits and source details are in [Journals.md](../01_Report/Journals.md). No downloads or model weights were published.
