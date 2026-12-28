# Rice lesion experiments

[Open Colab notebook](https://colab.research.google.com/github/Leafy-AI-90/AI/blob/rice-benchmark-v1/bench/Rice.ipynb)

## Scope

This is a new comparison on round 2 photographs only. The 174 original training images and prior external test sets are outside this experiment. Results are not interchangeable with historical R2. No original checkpoint or CSV is edited. Use a fresh output directory for each run.

* Read source and label caveats in ../leaf/SOURCES.md. RiceLeafDiseaseBD v3 comes from Mendeley 86s4jzj2m4.3. Paddy Doctor comes from Kaggle gouranshagarwal/paddy-disease. Equivalence with IEEE originals is unverified. fetch.py checks archive digests and pins 3 CSVs from backlog commit e743441.
* common.py joins rice group IDs, leaf group IDs and transitive pair links. All 200 lesion holdout photos remain locked. Prior leaf validation groups stay outside training. Remaining groups without leaf labels use a development split by source. No held out data drives model choice.
* All 44 additions match audit keys. Training gets 32, validation gets 7 and locked groups contain 5. Unknown pixels include previously reviewed marks without integrated decisions, new escalations, below cap marks, blurred positives, ambiguous boundary truncation, distortion and undersized marks. Preserve a radius of 128 pixels around unresolved points as in prior training. Positive polygons take precedence. Ordinary reviewed exclusions release surrounding pixels. No negative diagnosis follows from an empty photograph.
* Filter positive polygons by 15 px or 21 px axis aligned span depending on source. 504 RiceBD and 32 Paddy Doctor development training frames remain. Validation has 132 and 6 respectively. Excluding empty photographs makes this unsuitable for specificity estimates.
* Draw one crop per frame per epoch. Centre 75% near a random lesion and sample others uniformly. Apply random quarter turns. Weight positive BCE by 3 and add Dice. Alternatives include Tversky, scale and brightness perturbations, 384 or 512 pixel crops and overlapping Hann inference. Use one variable change per comparison. The first 2 models use the earlier Pyramid definition. Model 9 uses custom fusion over EfficientViT features. Model 13 uses frozen DINOv2 and a linear head with resolution rounded down to a multiple of 14. Pretraining differs by architecture so this compares complete recipes.
* Select on validation only. Review both sources separately and replicate finalists across seeds. Measure phone latency and memory separately. No phone profiling or independent evaluation is implied by CPU timings. Historical annotations and synthetic taps do not constitute independent field evidence.

## Reproduce

Run from repository root with Python 3.12, PyTorch, torchvision, NumPy, Pillow, segmentation-models-pytorch 0.6.0 and timm 1.0.32. Allow 22 GB for archive extraction and native frame cache. With existing JPEGs named by photo ID under photos, use only triage in fetch command.

```
python bench/fetch.py rice triage
python bench/checks.py
python bench/lesions.py --photos photos --labels labels --dest frames
python bench/models.py
python bench/train.py --arch 0 --out runs/pilot0 --pilot --epochs 1
python bench/train.py --arch 0 --out runs/screen0
python bench/report.py runs
```

compatibility.csv records random weight shape checks, plus 1 epoch software checks on 16 train and 2 validation photos for all 14 models. Timings use 10 post warmup CPU calls under concurrent load. No inference about relative speed is justified. run.json saves all validation counts and configuration. Exclude pilots from rankings. Model weight downloads for other architectures require working provider access. A separate longer CPU baseline uses 3 epochs and learning rate 0.002.

## Follow up comparisons

Run matched inference on the existing checkpoint and the same validation grid. The app uses starts at integer multiples of size minus overlap until the last tile covers the right or bottom edge. The Hann implementation samples pixel centres and floors each axis at 0.001. paired.py resamples whole groups within each source and estimates candidate minus reference pooled lesion IoU, with 10,000 draws at fixed threshold. Intervals are conditional on trained weights. Treat small group counts as exploratory. Keep per seed results separate.

```
python bench/overlap.py runs/screen0 overlap.json --overlap 64
python bench/paired.py runs/screen0 overlap.json --threshold 0.85
python bench/export_lesion.py runs/screen0 --threshold 0.85
```

Export requires ONNX and ONNX Runtime. Only the V3 Pyramid path was tested for export here. Other architectures may require operator changes or compression before app import. The original 3 epoch CPU pilot covered 536 training photographs and 138 validation photographs, with one random crop per training photograph in each epoch. The app package retains nonoverlapping tiles. Short pipeline checks covered 384 and 512 px, 64 px overlap, jitter and Tversky. They are implementation checks only.

### Observations from local runs

Overlap evaluation used identical 3 epoch weights and 138 validation images. Direction differed between sources at fixed threshold 0.85. Only two independent Paddy Doctor groups contributed, so this is insufficient to mandate overlap. Recheck weighting and capture scale with more groups. Keep held out data locked.

The first ConvNeXt pilot stopped under memory pressure at batch size 8. Its retry uses 2. Use one common feasible batch size in formal comparisons. Baseline input is 256 pixels. The DINOv2 adapter resizes to 252 for the 14 pixel patch grid. Model timings include CPU scheduling and should not determine a deployment winner.

For a sequential CPU screen after caching all pretrained weights, run `python bench/screen_cpu.py comparison`. This separate screen uses 3 epochs, seed 0, batch size 2 and learning rate 0.0003 throughout. Each completed directory contains run.json. Failed directories remain untouched. Use a new output root for retries. Never mix earlier pilot timings or baseline runs with this matched screen. This short schedule cannot replace multi seed confirmation.
