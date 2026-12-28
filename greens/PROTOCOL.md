# Phase 1 reproduction guide

The experiment reproduces the **whole-plant** task on Shanghai bok choy alone. It uses the recipe from [Leafy AI revision 8a71edc](https://github.com/Leafy-AI-90/AI/tree/8a71edcd01d297b8a9d281530b4e6214233e82ad) and the published version 1 partition. Earlier `leaf_train.py` runs also included rice. No rice, aerial cabbage or synthetic labels enter this fit. The handover's 0.921 is a reported point of comparison. Its original checkpoint and run-level counts were unavailable for numerical identity checks.

## Inputs and licences

- [Postharvest Shanghai Bok Choy Dataset for Pre-Cutting Sorting](https://doi.org/10.17632/84z7hs67fm.1), Yang, Yajie, He, Qiyong, Li, Xiuxian and Meng, Min (2026). Mendeley Data, version 1. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The release is unchanged. Review images are resized and annotated. The gallery uses JPEG previews and PNG masks. Model inputs use decoded original photos.
- [MobileNetV3-Large V2](https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth) from TorchVision, pretrained on ImageNet. The encoder and its upstream terms remain separate from Leafy AI code. The [acquisition script](src/acquire.py) checks both complete SHA-256 digests.
- The model, transforms and experiment loop adapt [rice_transfer.py](https://github.com/Leafy-AI-90/AI/blob/8a71edcd01d297b8a9d281530b4e6214233e82ad/scripts/rice_transfer.py) and [leaf_train.py](https://github.com/Leafy-AI-90/AI/blob/8a71edcd01d297b8a9d281530b4e6214233e82ad/scripts/leaf_train.py) under the [project MIT licence](LICENSE). See the [conversion comparison](reports/reconciliation.txt).
- This run used Windows CPU, Python 3.13.18, PyTorch 2.10.0+cpu, TorchVision 0.25.0+cpu and four PyTorch threads. Earlier documentation lists another software stack. Numerical equivalence across versions and machines is not assumed.

## Locked experiment

| Step | Choice |
|---|---|
| Input | Original unrotated RGB, stretched to 256 × 256 using Pillow bicubic resampling |
| Ground truth | Union of all original polygons on the 1,624 × 1,240 canvas using Pillow fill, then nearest-neighbour to 256 × 256. Boxes and orientation lines omitted |
| Labels | Background and visible annotated whole plants, including roots where annotated. No instance separation, geometry repair or pseudo-labels |
| Features | Frozen ImageNet MobileNetV3-Large layers 1, 3, 6, 12, 15 with pooled normalized RGB detail |
| Decoder | Pyramid, five 16-channel projections, bilinear fusion, two convolution blocks, dropout 0.08 and pixel shuffle |
| Optimization | 24 epochs per seed, AdamW at 0.002 with weight decay 0.01, cosine decay to 0.00006, gradient norm limit 5, batches of eight |
| Augmentation | One shared image/mask transform per batch, sampled from indices 0, 5, 2 and 7 in `turn` |
| Loss | Binary cross entropy with foreground weight 3 plus soft Dice loss |
| Scoring | Final epoch only, probability ≥ 0.85, no postprocessing or validation-based selection. Independent initializations 0, 1 and 2 |
| Uncertainty | Resample 10,000 times with replacement, NumPy generator seed 42. Sum TP, FP, FN before each metric. Report 2.5th and 97.5th percentiles per seed |
| Sensitivity | Freeze the same predictions. Remove validation members of mixed foreground groups, then bootstrap the remaining groups, keeping photos in each group together |

The primary estimate uses photos as the resampling units, as in the earlier protocol. Possible repeated plants make those intervals conditional. The secondary screen uses foreground correspondences from the supplied annotations. It is an exploratory data-quality diagnostic. It cannot prove biological independence. Grouped evidence is in [the audit](audit/README.md).

## Reproduction

Run from this `greens` directory in PowerShell. The instructions assume `uv`, Python 3.13 and curl. The data archive and ImageNet weights are retrieved only when missing. The independent audit uses a separate environment.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
$python = ".\.venv\Scripts\python.exe"
& $python -B src/acquire.py
& $python -B src/test_protocol.py
```

The optional online checks use the publisher metadata API and the fixed GitHub revision. The official data ZIP is sufficient for offline training once the weights are present.

```powershell
& $python -B src/acquire.py --verify-publisher
& $python -B src/reconcile.py
```

The supplied audit tables are ready for use. To regenerate them in a fresh copy without `audit/evidence`, run the following. Existing evidence is protected against overwrite.

```powershell
uv venv --python 3.13 audit/.venv
uv pip install --python audit/.venv/Scripts/python.exe -r audit/requirements.txt
.\audit\.venv\Scripts\python.exe -B audit/audit.py
```

For a fresh training run with automatic verification and reporting, use `.\Run.ps1 -Name repeat_01`. For an offline replay of the delivered models with refreshed reports, use `.\Run.ps1 -Replay`. Both use the existing audit evidence.

To run the stages individually, choose a new run directory. Training refuses to replace an existing run. Evaluation rebuilds its reports at the specified destination.

```powershell
& $python -B src/train.py --out runs/repeat_01
& $python -B src/evaluate.py --run runs/repeat_01 --out reports/repeat_01
& $python -B src/verify_report.py reports/repeat_01
& $python -B src/scorecard.py reports/repeat_01
```

To replay the three delivered checkpoints without retraining, use the same evaluation and verification commands with `--run runs/bok_v1` and a fresh report path. Checkpoints store decoder parameters only. The encoder file is required.

## One-image inference

```powershell
& $python -B src/predict.py photo.jpg mask.png --seed 0
```

The output is a binary 256 × 256 PNG for the union of plants. Seed 0 is a fixed example, chosen for reproducibility. The optional `--upright` flag applies EXIF orientation to new inputs. Never infer physical leaf area, disease or nutrient status directly from this output.
