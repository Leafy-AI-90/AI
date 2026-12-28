# Local verifier with multi-leaf training data

[Experiment rules](protocol.md) · Frozen models (local) · Training sources (local) · Audit (local) · [Independent comparison](../Benchmark/)

**Research only. Both arms failed blast retention.** The screen comparison (local) recorded 451/474 blast alerts and 108/420 healthy alerts for joint_veto, 440 and 97 for control, and 439 and 96 for multi. The new 15 photos yielded one fewer healthy alert and one fewer blast alert in aggregate versus control. Both arms kept 17/17 held archive blast alerts and gave 2/11 healthy alerts. This small archive result did not predict safety on the original screen. No threshold adjustment followed.

The experiment leaves the historical models and defaults intact. It adds an optional veto to [joint_veto](../../17_Multiscale/Blind/README.md). It can clear an existing photo alert and both masks. It cannot create new detections. Its safety depends on retaining all previous blast alerts and marked lesion matches.

## Run locally

From the Leafy AI folder, provide a new output path.

~~~powershell
.\Outputs\20_Multileaf\Training\predict.ps1 -Arm multi -Image .\leaf.jpg -Grid 512 -Output .\leaf-result.png
~~~

Use `-Arm control` for the matched historical-only model. Both support 128 and 512. All paths decode native RGB after EXIF orientation. The alert uses the existing 8-connected region of at least eight pixels on the 128 grid. A non-alerting photo can still contain smaller marks. [Predictor](predict20.py) · [PowerShell wrapper](predict.ps1) · Live checks (local)

## What differed

Both models started from the same random weights. Both used every historical Round 17 fit photo (local) once per pass, including 69 dense blast images, 95 partially marked positives, 93 brown-spot images and 182 healthy-labelled images. The 68 original development photos were only used for selection and checks. No 48-pair evaluation, Rifat screen, protected set, Round 18 gallery or new held images entered optimization.

For each of 16 passes, control had 15 additional random historical healthy repeats. Multi replaced those repeats with all 15 new training photos. This keeps 454 photo slots per epoch, 15 updates per epoch, 240 updates per model. The treatment changes both source and diversity. A beneficial effect would require independent checks against the equal-budget control. The held archive uses [source labels](https://doi.org/10.5281/zenodo.21140529) and contains no new segmentation truth.

| Measure | Control | Multi |
|---|---:|---:|
| Distinct fit photos | 439 | 454 |
| Shared photo exposures | 7,024 | 7,024 |
| Additional exposures | 240 repeats | 240 new-source views |
| Two-scale sampled centers | 14,528 | 14,528 |
| Selected epoch | 16 | 16 |
| Trainable parameters | 11,273 | 11,273 |
| Optimization and scoring, seconds | 4.30 | 4.43 |
| Weighted development loss | 0.3031 | 0.3111 |
| Blast loss | 0.3335 | 0.3463 |
| Healthy loss | 0.1163 | 0.1064 |
| Brown-spot loss | 0.6378 | 0.6714 |

Control weights (local) · Multi weights (local) · Control epochs (local) · Multi epochs (local) · Control exposure (local) · Multi exposure (local)

## Evidence and limitations

Each training photo forms a bag of local patches. Historical marked regions supply positive or brown-spot centers. The two strongest spatially separated A responses and the strongest remaining contrast edge supply healthy centers even without an alert. Only 11/15 new photos had any A pixel reaching 0.90. All 45 centers from the 15 photos were sampled during the experiment. The healthy loss applies to the higher-scoring of two local views sampled per photo. This is weak supervision. It does not assert pixel boundaries or blade identity. Historical bags (local) · New healthy bags (local)

The [verifier](verifier.py) is a small CNN trained from scratch. It combines local color differences, luminance and local contrast at two scales (32 and 80 pixels on the 512 grid) resampled to 24 pixels. It sees no source identifier, absolute location, image dimensions or whole frame. Local texture can still carry source clues. The old SegFormer weights and all prior policies are frozen. During fitting, the patch sampler rotates up to 180 degrees, mirrors, jitters the center by up to 2.86 pixels, scales 0.82–1.16 and changes exposure, color, gamma, blur and noise. Inference averages four reflection views. The score is a classifier output with no clinical or field calibration.

Development-selected loss improved for the healthy class but worsened overall. Both verifiers removed the same one of two prior alerts among 36 healthy development photos, Islam0427. They retained all 15 blast alerts and two alerts among 17 brown-spot images. The static protections allowed the CNN to intervene on just one healthy and **zero blast photos** in development. This cannot establish the safety of applying the veto to blast alerts. Earlier models used these photos for development or prior experiments, and A fitted two of the 15 blast photos. Development replay (local)

## Verification and reproduction

[Verification code](verify20.py) checks all 32 snapshots, maximum parameter changes, development selection, seeded schedules, absence of development IDs from fitting, and matching shared records. Training took seconds on three CPU threads after preparing local caches. Timing excludes source decoding, frozen network inference during preparation and the independent benchmark.

In a fresh project copy with the original training inputs and an empty Training output directory except the Python scripts, use the project environment from its root. The training runner refuses to overwrite locked models.

~~~powershell
$env:PYTHONPATH="$pwd\RicePilot\Training;$pwd\RicePilot\Training\.deps;$pwd\Outputs\06_Code"
$env:OPENBLAS_NUM_THREADS='1'
$env:HF_HUB_OFFLINE='1'
$py=(Get-Item PostTraining\.venv\Scripts\python.exe).FullName
Set-Location Outputs\20_Multileaf\Training
& $py prep.py
& $py addon.py
& $py fit20.py
& $py verify20.py
~~~

[Legacy preparation](prep.py) · [New-source preparation](addon.py) · [Training and selection](fit20.py)
