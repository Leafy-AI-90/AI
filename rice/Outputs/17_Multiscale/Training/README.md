# Multiscale training and inference

Locked weights (local) · Selection and tensor deltas (local) · All epochs (local) · Replay audit (local) · [Benchmark](../Benchmark/) · [Decision rules](../Fusion/protocol.md)

The M experiment learns a local RGB correction to a frozen A probability map. Only 9,500 new parameters changed across all 20 parameter tensors. The SegFormer B0 encoder, A pyramid head, 256-pixel context model and B boundary model stayed frozen. B and context enter the downstream decision rules. Training uses only the RGB, labels and A prior.

## Use one image

From the Leafy AI project folder, with a fresh PNG destination in an existing folder, run

```powershell
.\Outputs\17_Multiscale\Training\predict.ps1 -Image 'leaf.jpg' -Output 'mask.png' -Grid 512
```

Omitting `-Mode` reads the round's selected.json, falling back to A_filtered if absent. To compare explicit experiments use `-Mode A_filtered`, `combined`, `M_raw`, `M_filtered`, `separate`, `detail`, `learned`, `fusion`, `margin` or `joint`. The native reader honors EXIF orientation. Grid 128 and 512 return binary square masks on the resized frame. The JSON alert always refers to 8 connected pixels on the 128 grid with diagonal connectivity. Joint may run 9 additional frozen A tiles on active photos with both dimensions at least 1,024. The explicit M_raw smoke check (local) used Rifat0001, a training original.

[Python API](multiscale.py) exposes `predict(im,a,c,model)` and `scales(im,a,c,model)`. Use `model=multiscale.load()` once. Pass a native RGB PIL image or crop plus its aligned 512-square A probability map. The c argument is unused inside M. The local network has a half-resolution detail path, a quarter-resolution context path with dilated convolutions, and a subpixel decoder. For each of two aspect-preserving views, 512 and 1,024 long edge, the local residual is bilinearly mapped to the A grid and added to A logits after clipping probabilities to [0.005, 0.998]. The final map averages the two sigmoid outputs. A severe prior miss at 0.005 needs a logit increase of 7.49 to cross 0.90 on one scale. This constrains new detections. Upscaling low-resolution originals cannot recover missing detail.

## Original-level split

[Preparation](prepare.py) verifies original SHA, native orientation and 2×2 RGB sums against cached A inputs. Roster (local) has 507 original hashes. Groups use supplied IDs, the known Hasan0074/0078 pair and connected thumbnail matches at normalized correlation ≥0.99 under rotations and reflections. This catches near-identical frames, with no guarantee of separating every repeated leaf. The split precedes crops. Overlap check (local) covers file identity with the evaluation pools. No evaluation photo was used to fit or choose this checkpoint.

- Fit comprised 69 dense blast frames, 95 human-approved partial masks, 93 brown-spot frames and 182 healthy frames (156 Islam and 26 AACS). Blast references contain 378 small components including 69 tiny on 21 photos.
- Development (local) kept the previous 13 blast and 17 brown frames and added PS26, PS41 and a seeded draw of 30 Islam and 6 AACS healthy photos. It contains 59 small components including 11 tiny. All 11 are on PS26 and PS41.
- A previously fitted 238 of these fit originals and both added positive dev originals. A previously used the original 30 dev frames for selection. Other experiments have used the healthy pool. The new split holds originals out of M optimization. It cannot estimate generalization independently of all earlier training.
- Small means under 512 pixels and tiny means at most 64 pixels on 512-square labels, using 8-connectivity.

## Randomized optimization

[Training code](train_head.py) performs 12 complete passes over 439 originals, 30 stratified steps per pass, 360 AdamW updates, cosine learning rate 0.003 to 0.0002, and gradient norm cap 3. Five CPU threads took 40.5 seconds for preparation, 163.2 seconds through epoch 12, 167.3 seconds including reload and lock after preparation. Training seeded PyTorch at 17051. Each sample seed equals 17051 + 10000 × epoch + roster index. All 5,268 view records (local) have distinct tensor hashes and angles.

Each original contributes four whole-frame views and eight focused views. The 192-square training window uses an isotropic affine transform and masks padded regions out of losses. Focus crops span an effective long edge of 670–1,350 for tiny and healthy edge crops or 380–1,080 otherwise. Center jitter reaches ±14% of the span. Rotation spans ±180°, with 2,677 reflections. Gain and gamma range from 0.82 to 1.18, RGB multipliers from 0.93 to 1.07, contrast from 0.85 to 1.15, and Gaussian noise standard deviation from 0 to 0.014. A 3×3 average blur affected 809 views.

| View | All epochs | Through selected epoch 4 |
|---|---:|---:|
| Whole frame | 1,756 | 583 |
| Tiny focus | 138 | 51 |
| Other small focus | 622 | 209 |
| Larger positive focus | 552 | 178 |
| Brown-spot focus | 744 | 248 |
| Healthy contrast edge | 728 | 245 |
| Healthy high response | 728 | 242 |
| **Total** | **5,268** | **1,756** |

The 182 healthy originals each supplied 4 edge, 4 high-response and 4 full views. The edge proxy is a local luminance gradient ≥18 at 256, with sampling among the 96 strongest A locations near such gradients. These locations may include background edges. The objective penalizes the strongest 96 student responses on each healthy view, brown-spot marks, and reviewed clear areas. Dense positives receive weighted pixel and Dice losses. Partial masks supervise only approved marks and known clear pixels. A one-sided penalty protects high-confidence true positive pixels. All marked views retained at least one labeled pixel. Focus counts indicate sampled targets, without claiming every lesion survived each transform.

## Development choice

The score uses raw pooled IoU + 0.30 × small recall + 0.15 × tiny recall − 0.12 × healthy flag rate − 0.30 × brown overlap fraction − 0.10 × lost A match rate − 0.20 × lost A positive alert rate. Components use Hungarian maximum IoU assignment with acceptance at 0.5. The development alert uses bilinear projection and a fixed 0.90 cutoff. The best of the twelve full epochs was copied to model.safetensors. Epochs 5–12 contributed 3,512 extra views to the experiment, excluded from this checkpoint. Epoch 12 (local) is available as a diagnostic.

| Raw predictor | Pooled IoU | Small | Tiny | Healthy flags | Blast flags | Brown overlap | Lost A matches |
|---|---:|---:|---:|---:|---:|---:|---:|
| A (local) | 0.5189 | 15/59 | 0/11 | 8/36 | 15/15 | 1.33% | 0 |
| M epoch 4 | 0.5191 | 16/59 | 0/11 | 5/36 | 15/15 | 1.78% | 0 |
| M epoch 12 | 0.5212 | 16/59 | 0/11 | 6/36 | 15/15 | 2.73% | 3 |

These are development numbers. The benchmark separately measures native-decoded final systems.

## Reproduce

Use a fresh project copy with this folder's source files, prior outputs and the original Rice_handoff.zip. Keep the delivered locked directory intact. From the copy's project root run

```powershell
$env:PYTHONPATH="$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps;$pwd\Outputs\06_Code"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$py=(Get-Item PostTraining\.venv\Scripts\python.exe).FullName
Set-Location Outputs\17_Multiscale\Training
& $py prepare.py
& $py train_head.py
& $py audit.py
```

[Audit](audit.py) replays every randomized image, checks the fit roster and schedule, verifies checkpoint hashes and parameter changes, recomputes all 68 dev maps and compares the selection metrics. Replaying augmentation seeds within the same CPU environment is distinct from guaranteeing bitwise-identical optimization on other hardware.
