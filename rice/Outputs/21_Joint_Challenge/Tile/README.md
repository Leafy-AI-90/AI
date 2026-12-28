# Two-grid consensus

The locked inference entry point is `tile_consensus.refine(im,a,c,b,m,base128,base512,zoom=None)`. Pass a native EXIF-corrected RGB PIL image and two boolean Joint_veto masks. The four global probability arguments are ignored. The optional 512-square zoom is the round 17 `tiles.tiled` map or its equivalent. Omitting zoom recomputes it. The result contains mask128, mask512, eligible, reason and diagnostics. The SHA-256 lock covers the inference code, local model and tile dependency, roster, preparation, checks, and development evidence.

## Rule

Process every baseline alert with a native short side of at least 896 pixels. This keeps the first magnification at 1.14 or less relative to native sampling on the shorter axis and the second at 1.29 or less. Each view directly evaluates frozen A on nine overlapping 512-square windows with complementary squared-sine ramps. View 1 uses an upright 1024-square canvas and stride 256. View 2 uses a quarter-turn on a 1152-square canvas and stride 320. Undo that turn and use exact fractional-area averaging back to 512.

Pair isolated 8-connected supports at probability 0.75. Both areas must be 8 through 128 at 512. Require IoU at least 0.60, smaller/larger area at least 0.65 and centroid separation at most two pixels and one quarter of the square root of smaller area. Require both estimates at least 0.99 at one shared pixel. Keep the connected mean-probability 0.90 core of 8 through 80 pixels. Relative to a surrounding ring require local red-minus-green contrast of at least 15 and green brightness gain no greater than 25. Sort by shared peak plus bounded agreement, area and contrast terms.

Sample 128 independently using the lower-right point of a half-pixel tie on the 512 raster, an approximation to native nearest-neighbor resampling. Keep one connected component of one to five projected pixels. For each output grid independently, skip every proposal that intersects or touches any existing component including earlier additions. A maximum of three can be added per grid. Every existing pixel and component remains unchanged. The 512 and 128 masks can therefore contain different accepted additions.

## Evidence and limits

Only the 17_Multiscale training roster supplied the images. The 50 originals with sufficient native resolution included 5 fully labeled, 14 partially labeled and 31 healthy. The full-label set included four fit images and one development image. Both sets informed threshold selection. This is calibration evidence and cannot establish generalization. The development baseline uses the earlier round 17 joint variant. Scoring against Joint_veto runs separately after lock. Partial annotations are excluded from IoU counts. Both truth grids are generated independently from original masks using nearest resampling. The evidence file lists individual active flags, proposal counts, accepted additions, new strict and new tiny matches. The forced columns ignore the baseline alert gate for diagnostics only.

| Grid | Additions on fully labeled images | New IoU ≥ 0.5 matches | New tiny matches | Lost matches |
| --- | ---: | ---: | ---: | ---: |
| 512 | 3 | 3 | 2 | 0 |
| 128 | 3 | 2 | 1 | 0 |

Tiny means area up to 64 at 512 or 4 at 128. Zero additions on the 14 partial or 31 healthy frames under the gate. One healthy frame would receive an addition on both grids if the gate were bypassed. Fresh inference on one fit alert reproduced cached outputs on both grids. It took 1.97 seconds with four CPU threads and cached first grid. Per-row preparation seconds include additional model evidence and first grid when missing. They are not incremental latency measurements.

## Reproduce development checks from workspace root

```powershell
$env:PYTHONPATH="$PWD/RicePilot/Training;$PWD/RicePilot/Training/.deps"
$env:HF_HUB_OFFLINE='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$python="$PWD/PostTraining/.venv/Scripts/python.exe"
Set-Location Outputs/21_Joint_Challenge/Tile
& $python prepare_tile.py
& $python check_tile.py
```

The preparation script reuses existing Tile/cache entries and requires the original handoff archive plus training assets. Repeating the checks updates development.json with a new integration duration. The lock identifies the original evidence snapshot and must stay fixed.

