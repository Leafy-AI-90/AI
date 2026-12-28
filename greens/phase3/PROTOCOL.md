# Tap-guided baseline

Validation viewer (local build) · [Per-leaf pixel counts](runs/grouped96/counts.csv) · [Tap sensitivity](runs/grouped96/offset_taps.csv) · [Group split](data/manifest.csv)

## What was trained

The model takes a photograph and one point and returns one binary mask. The target is the visible blade selected by that point. Other foliage is outside the target for that tap. The same photograph can produce different targets. No nutrient or disease labels enter training.

The [review snapshot](data/review.json) is byte-identical to the exported Phase 2 review with SHA-256 `9cafbf4a86d40ae537860cacbffda37eac96323dcd3818117334ebc05980b45e`. The 108 accepted leaves include all 30 accepted geometry edits. Two rejected leaves and one flagged leaf are excluded. The mask folder contains one PNG per approved leaf rasterized on its original review grid. The new manual traces and the proposed correction have never been used for either fit.

| Checkpoint | Leaves | Photos | Groups | Purpose |
|---|---:|---:|---:|---|
| [Grouped fit](runs/grouped96/decoder.safetensors) | 96 | 42 | 13 | Evaluate on the 12 pilot validation leaves in 6 photos from 3 other observers |
| [Full fit](runs/full108/decoder.safetensors) | 108 | 48 | 16 | Initial prototype using every accepted outline |

The group sets are disjoint in the evaluation run. All 59 accepted leaves from the related Philippine series stay together in training. Each fit starts from the same Phase 1 checkpoint. Neither the full fit nor any mask from it is used to report validation accuracy. The 12 examples are an existing pilot holdout, not a new independent field test. The limited number of independent groups and the imbalance across collections constrain conclusions.

## Protocol

- Load the oriented source rendition whose checksum matches the review. Preserve aspect ratio inside 256 × 256 pixels, pad with a neutral colour and resize the binary target with nearest-neighbour interpolation. The input tap uses the review grid and the same spatial transform.
- Reuse the frozen ImageNet MobileNetV3-Large encoder and initialize the Pyramid decoder from [Phase 1 seed 0](../runs/bok_v1/seed_0/decoder.safetensors). The fourth input plane is a Gaussian centred on the tap. It enters the decoder separately so RGB features can be cached. The decoder compares features across the image to those at the tap and combines them with several widths of the Gaussian. All decoder weights are trainable.
- Use seed 37, four CPU threads, batches of up to eight, 40 epochs, AdamW at 0.002 with weight decay 0.01 and cosine decay to 0.00006. Clip the gradient norm at 5. The objective is foreground-weighted binary cross entropy with positive weight 3 plus per-example soft Dice loss.
- Each training presentation samples one of the reviewed tap and five deterministic additional points from the interior of its manual mask. All eight square symmetries are available for the shared transform of features, point plane and target. No automatic mask generation is used.
- Use only the final epoch and a probability cutoff of 0.5. Undo padding and resize probability to the exact review grid by bilinear interpolation before thresholding. No connected-component filtering or morphological refinement is applied. The first scoring attempt used native image dimensions against preview-grid targets and stopped before recording metrics. After correcting the grid, scoring reused the completed checkpoint. The original fit script (local build) is preserved to match the training hash. Use [the corrected script](src/train.py) for reproduction.

## Held-out evidence

| Metric | Result |
|---|---:|
| Mean leaf IoU | 48.52% |
| Mean leaf Dice | 64.13% |
| Mean precision | 64.84% |
| Mean recall | 76.12% |
| Pooled pixel IoU | 42.78% |
| Mean boundary F1, 3 review pixels | 16.53% |
| Original taps inside the prediction | 12 / 12 |
| Mean IoU over four shifted taps per leaf | 42.87% |
| Shifted taps inside the prediction | 48 / 48 |

The primary metrics average the 12 individual leaves equally. The pixel-pooled score gives larger masks more influence. Boundary F1 pairs each mask's one-pixel inner edge with the other edge within a three-pixel Euclidean tolerance. Shifted taps move 65% of the distance to the first edge along each cardinal direction. These taps probe sensitivity and do not add independent samples. The diagnostic replay reproduced the 12 stored masks with zero pixel differences.

Across the 12 prompts, **50,321 of 265,970 predicted pixels (18.9%) fell on a different accepted blade**. This counts only neighbours with accepted annotations. It underestimates potential spill onto unlabelled leaves. Two taps in I105660176 account for 36,097 of those pixels. Compare leaf 2 of that photo (24.8% IoU) with leaf 2 of I105660185 (76.1% IoU) in the viewer. Visible edge accuracy and separation of touching leaves need improvement. The Phase 1 whole-plant score is not comparable to this instance task.

## Local use

Run from `greens/phase3` in PowerShell. The existing greens environment, audit dependencies, frozen encoder and reviewed photos are required. The two decoder files rely on [the model definition](src/tap.py) and encoder weights (local build).

```powershell
$python = "..\.venv\Scripts\python.exe"
& $python -B src/smoke.py
& $python -B src/tap.py ../phase2/photos/W17835760.jpg 1118 638 example.png
```

Coordinates are integer pixels in the EXIF-oriented input. The example writes a native-size binary mask. The CLI refuses to overwrite an existing output file. The smoke test checks that two different taps on one training photo produce distinct masks containing their respective taps. This is a functionality check.

The experiment can be rebuilt in a separate copy with an empty runs directory. Run `src/prepare.py`, `src/train.py`, `src/diagnose.py`, then `src/smoke.py` using the same Python command. Training refuses to overwrite completed checkpoints. The [grouped configuration](runs/grouped96/config.json) and [full configuration](runs/full108/config.json) record software versions, training source hashes and input hashes. Source credits and licence labels are in the manifest. The collection includes noncommercial and share-alike photography. No dataset or model has been uploaded.
