# Tiny lesion contour experiment

The sole inference dependency in this folder is tiny.py, using NumPy, SciPy and Pillow. The caller supplies oriented RGB PIL input, frozen A, C, B and M sigmoid fields and the two joint_veto boolean masks. B and M are already represented in the caller's masks. No filenames, source metadata, labels or sample-specific features enter the algorithm.

On existing 128 alerts with three or more prior 8-connected regions of area 8–128 on the 512 grid, consider up to 64 local A peaks. Each must lie away from the original prediction. Find the connected 40% contrast contour around a peak of (R − G) − 0.35G within three pixels, relative to an 8–12 pixel surrounding annulus. Independently repeat on 1024 RGB at finer effective smoothing and 34% contrast, and require area-weighted intersection over union of at least 0.85, relaxed to 0.75 below 32 pixels. Both views come from the same photo, so this tests stability rather than statistical independence. Require A concentration, compactness and color contrast with corroboration from C or particularly strong color change. The method can recover a 12–100 pixel component, including some larger than the 64-pixel tiny scoring boundary. Up to three isolated regions can be added. Project via nearest 512 pixel centers to 128 only if the result has one component of 1–4 pixels clear of all existing regions.

Every existing predicted component is unchanged by construction. A reference lesion can still intersect two components, or an added component can cover two labels. Those risks require scoring. Added regions can be unmarked visual spots or background. The prior-count gate excludes sparse cases and the image-level alert cannot improve. Blurred details, leaf edges and atypical colors can fail the contour checks.

## Development

From the project root in PowerShell with the project Python environment, run the following for a fresh development cache. The local cache contains derived context and baseline maps for the approved rows only.

    $env:PYTHONPATH='RicePilot/Training;RicePilot/Training/.deps'
    $env:HF_HUB_OFFLINE='1'
    $env:OPENBLAS_NUM_THREADS='1'
    $env:OMP_NUM_THREADS='2'
    $dir='Outputs/21_Joint_Challenge/Tiny'
    & PostTraining/.venv/Scripts/python.exe -B "$dir/prepare_tiny.py"
    & PostTraining/.venv/Scripts/python.exe -B "$dir/audit_tiny.py"

The roster is 17_Multiscale/Training/logs/roster.csv. All 69 fully labeled fit Blast photos and all 68 development photos are replayed. The 15 development Blast masks and 69 fit Blast masks use original nearest-resampled labels with 8-connectivity and max-sum one-to-one IoU matching, then a 0.5 threshold. All remaining dev inputs check output behavior without assuming reference segmentation. Partial annotations are excluded from these scores. The initial image-contrast investigation also examined approved partial fit masks. Tiny means ≤64 pixels on 512 or ≤4 on 128.

Thresholds and projection were developed using fit and development. An initial broader gate gave extra unmatched regions and majority projection missed a coarse-grid match. Higher persistence requirements, stronger contextual agreement and nearest projection eliminated those errors in development. Only two dev photos contribute the 11 native tiny regions, both previously seen during A fitting. These are calibration figures subject to substantial overfitting risk. No prior evaluation images, reports or results entered development. The independent evaluation is separate.

The lock hashes the inference and development files. Replaying development on other machines can change numeric roundoff and file hashes. No post-evaluation tuning is part of this experiment.
