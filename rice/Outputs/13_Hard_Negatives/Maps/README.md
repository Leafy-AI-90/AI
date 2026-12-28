# Prediction maps

Files ending in _benchmark.npy contain aligned 512-grid probability maps on the 48 mask pairs. Files ending in _screen.npy contain 128-grid probability maps on the 894-photo screen. Each has adjacent JSON containing ordered IDs, checkpoint and map hashes, timing and encoder equality checks.

HN and control are the development-selected models. HN8 and control8 are separately reported end-of-training diagnostics. A and the frozen context are read from the earlier map archive (local).

## Cache lifecycle

The primary run used 124 temporary float32 feature batches beneath Maps, occupying 4,568,536,256 bytes. They were removed after scoring. The predicted probabilities and their manifests remain. Benchmark/cached.py creates a temporary directory when a checkpoint's probability maps are missing. It rebuilds the image pyramid from the fixed A encoder, checks probability thresholds against the previous A maps, applies the requested heads, and automatically removes its own temporary files. Allow at least 6 GB of free space for regeneration.

The separately scored regional classifier derives the same feature tensors from source photos in memory as it runs. Regeneration was verified on the first and last batches from both the screen and benchmark, covering 22 photos and all five tensors per batch. The maximum absolute difference was zero. No saved evaluation-feature files are required.

The separate training feature cache (local) holds the 391 training and 30 development examples. It is independent of this evaluation directory. See [training instructions](../Training/README.md) for setup.

## Reproduce from the Leafy AI directory in PowerShell

~~~powershell
.\Outputs\13_Hard_Negatives\Benchmark\run.ps1
.\Outputs\13_Hard_Negatives\Benchmark\run.ps1 -Regional
~~~

The first command verifies or reconstructs the probability maps and reruns the main comparison. The second additionally regenerates the regional evaluation from RGB photos. Neither command refits the models. The external healthy cohort is evaluated only for the main study.

