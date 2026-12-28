# Leafy AI | Shanghai bok choy

**Phase 1 · 28 December 2026**  
Visual review (local build) · [Full scorecard](reports/RESULTS.md) · [Dataset audit](audit/README.md) · [Reproduce the run](PROTOCOL.md)

The frozen MobileNetV3-Large encoder and Pyramid decoder reached **91.86% IoU** on the original 115 validation photos, averaged over three training seeds. The mean was **91.82%** on 100 photos after excluding suspected overlap with training. Each model ran for 24 epochs on the same 460 training photos. No cutoff or epoch was selected using the validation results.

| Seed | IoU | Dice | Precision | Recall | Screened IoU |
|---:|---:|---:|---:|---:|---:|
| 0 | 92.18% | 95.93% | 95.86% | 95.99% | 92.10% |
| 1 | 91.33% | 95.47% | 96.14% | 94.81% | 91.35% |
| 2 | 92.07% | 95.87% | 95.93% | 95.81% | 92.01% |
| **Mean** | **91.86%** | **95.76%** | **95.98%** | **95.54%** | **91.82%** |

The handover cites 92.1% IoU. The present run measures the same kind of whole-plant overlap using bok choy alone. The earlier repository experiment also used rice images, and the original handover checkpoint was unavailable for a direct comparison.

## What the model learned

The target is every annotated plant in a conveyor photograph combined into one binary mask. The model can include stalks, roots and multiple leaves. It has no tap input. Separating one choy sum leaf, preserving its colour under phone lighting and predicting nutrient concentrations require separate evidence.

**Frame edges were the clearest weakness.** On 17 photographs where reference outlines touched the frame, the three runs scored 86.20–87.76% IoU. On the other 98 they scored 93.08–93.68%. This descriptive comparison combines annotation and model effects.

Two cases in the viewer (local build) illustrate the difference. On `hik_0567`, the seed 0 prediction includes visible upper-left foliage outside the reference. The score penalizes this as extra tissue. On `hik_0546`, the model misses part of the labelled plant against the right edge. These are distinct errors even though both lower overlap.

## Data quality

1. The [publisher’s ZIP](https://doi.org/10.17632/84z7hs67fm.1) matched its advertised SHA-256. All 575 internal JSON checksums failed. The cause is unresolved. The released polygons use **pixel coordinates**. All 52,288 vertices agree with the [previous Leafy AI conversion](reports/reconciliation.txt).
2. Seven of the 909 polygons self-intersect. The experiment preserved the supplied vertices and source split. All 575 independently reconstructed masks match the [training ledger](runs/bok_v1/split.csv).
3. No exact photo duplicates were found. Foreground matching flagged 16 pairs spanning the split. This pair (local build) shows three plants moving together on the conveyor. The [sensitivity score](reports/sensitivity.csv) excludes every validation photo in a group linked to training. The 97 retained groups are inferred from image features and may still share plants.
4. The [scorecard](reports/RESULTS.md) gives all per-seed 95% intervals, single- and multiple-plant results and difficult cases. The viewer (local build) works offline and includes all 115 validation photos, reference masks, seed-specific predictions and error maps.

## Files and checks

| Material | Location |
|---|---|
| Verified archive and frozen backbone | Original ZIP (local build) · ImageNet weights (local build) |
| Audit evidence | [Summary](audit/evidence/summary.json) · Sample overlays (local build) · [Foreground groups](audit/evidence/plant_groups.csv) |
| Final decoders and logs | [Seed 0](runs/bok_v1/seed_0/) · [Seed 1](runs/bok_v1/seed_1/) · [Seed 2](runs/bok_v1/seed_2/) · Training log (local build) |
| Evaluation | [Per-photo counts](reports/per_photo.csv) · [Metrics](reports/metrics.csv) · [Subgroups](reports/subgroups.csv) · [Verification](reports/verification.json) |
| Run locally | [PowerShell runner](Run.ps1) · [Training](src/train.py) · [Inference](src/predict.py) · [Replay](src/evaluate.py) · [Independent checks](src/verify_report.py) |
| Reproduction | [Setup, configuration and attribution](PROTOCOL.md) · Checksums (local build) |

From this directory, `./Run.ps1 -Replay` rebuilds and checks the reports from the saved models. The independent report check decodes all displayed masks and recounts their pixels. The manifest covers the delivered files outside installed dependency directories and excludes itself.

Source images and annotations by Yajie Yang, Qiyong He, Xiuxian Li and Min Meng (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review sheets and previews resize photographs and display derived annotations. See [the audit](audit/README.md) for inspection coverage.
