# Shanghai bok choy • Release and split audit

[Phase 1 protocol](../PROTOCOL.md) · [Summary](evidence/summary.json) · Sample overlays (local build) · [Foreground groups](evidence/plant_groups.csv) · [Replay](#replay)

**Use the original 460 training and 115 validation images to reproduce whole-plant segmentation.** The release contains usable pixel polygons, but its internal checksums fail for every label. The fixed split also contains likely repeated views of plants. Report the benchmark with a second calculation excluding the 15 validation photos linked to training by the foreground screen. Neither calculation establishes performance on independent choy sum leaves.

## What was checked

The [published version 1 archive](https://doi.org/10.17632/84z7hs67fm.1) contains **575 RGB photographs and 909 whole-plant polygons** from two Shanghai bok choy cultivars. All 575 JPEG files decoded at 1,624 × 1,240 pixels. All filenames, label image paths and recorded dimensions agreed. The 575 unique IDs followed the fixed split lists and expected order. The release contains no separate test partition.

| Released state | Train | Validation | Total |
|---|---:|---:|---:|
| No listed defect | 288 | 73 | 361 |
| Yellow basal leaves | 125 | 32 | 157 |
| Root residue | 156 | 39 | 195 |
| Both | 156 | 40 | 196 |
| **Plant annotations** | **725** | **184** | **909** |
| **Photographs** | **460** | **115** | **575** |

The four counts describe postharvest sorting categories. Each plant has a rectangle and polygon with a shared group ID and matching category. There are 864 direction lines and 45 plants without a line. Only polygons contribute to the binary target. Of the 575 frames, 397 contain one annotated plant and 178 contain two to six.

### Archive integrity

| Check | Result |
|---|---|
| Archive size | 187,474,918 bytes |
| SHA-256 | `0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160` |
| ZIP records | 1,156 regular files and three directory entries. All file CRC checks passed. |
| Internal SHA-256 manifest | 580 matches covering 575 JPEGs, both split files, metadata, readme and licence |
| Internal discrepancies | All 575 label JSONs differ from their listed digests. LF conversion, final newline removal or both resolved zero mismatches. |

The outer hash matches the [prior project ledger](https://github.com/Leafy-AI-90/AI/blob/leaf-click-v1/leaf/SOURCES.md). This establishes which archive was used. It cannot authenticate the internal labels against the publisher’s conflicting hashes. The cause remains unresolved. [All expected and observed hashes](evidence/checksums.csv) are preserved.

### Coordinates and rasterisation

Both source metadata and the source readme describe normalised polygons in an `instances` array. All 575 released labels instead contain a `shapes` array with version `v4.0.0-beta.1`. Each of the 909 polygons includes a coordinate larger than one. The 52,288 vertices are finite and lie within the inclusive image edges. The review overlays align in original pixel coordinates.

- **Seven self-intersections** occur in six training frames and one validation frame (local build). The [polygon ledger](evidence/polygons.csv) records instance numbers and intersection locations. No geometry was repaired or discarded.
- **112 polygons** touch a continuous outer edge. Of those, 18 reach exactly the image width or height. They remain at the supplied coordinates. Pillow clips the fill at the raster boundary. First 12 cases (local build) · Remaining six (local build)
- **71 frames** contain overlapping filled polygons. Filling their union counts shared pixels once. Individual plants must not be inferred from connected components of this union.
- **Every mask matched the training pipeline.** Filling polygons at native size and resizing by nearest neighbour to 256 × 256 yielded 5,281,503 training and 1,335,114 validation foreground pixels. All 575 per-image IDs, assignments, plant counts, areas and raw 0/1 mask SHA-256 values agreed with the [training ledger](../runs/bok_v1/split.csv).

The visual review covered all self-intersection and width/height-limit frames, plus 12 selected frames (local build). That gives 35 distinct overlays at contact-sheet resolution. It was a check of coordinate interpretation and exceptions. The outlines enclose stems, pale bases and multiple leaves together. Some edge foliage in `hik_0460` and `hik_0575` lies outside all supplied outlines. A prediction there can count as false positive even when the tissue is visible.

## Duplicate and split audit

**No JPEG byte duplicates or identical decoded RGB frames were found.** The release lacks stable physical-plant identifiers. A conveyor can present the same plant in several different images.

### Thumbnail screen

The [all-pairs check](duplicates.py) compared all 165,025 pairs using 12 × 12 bilinear grayscale thumbnails. Each pair takes the largest Pearson correlation over four rotations with and without a reflection. The strict threshold above 0.92 flagged **20,155 pairs**, including 6,507 across splits. Transitive closure linked 416 training and 103 validation photographs into one 519-image group. This group cannot be interpreted as one plant.

The four highest cross-split correlations (local build) show how much of each frame consists of the same conveyor and rails. Leaf silhouettes can differ at a correlation above 0.99. Conversely, only six of the 16 cross-split foreground matches below cleared the thumbnail threshold. [Candidate pairs](evidence/similarity.csv) · [Per-photo thumbnail groups and hashes](evidence/photos.csv)

### Foreground screen

The [second check](plant_pairs.py) used foreground texture independently of the thumbnail threshold and model predictions. It found 45 candidate pairs, of which 26 were within training, three within validation and **16 across the split**. The 16 cross-split edges connect 16 training photographs and 15 validation photographs. Two training frames link to `hik_0554`.

The strongest cross-split pair (local build) shows three plants with matching leaves and veins translated together along the belt. There are 44 geometrically consistent points across a 702-pixel span at half resolution. Some flags have much weaker support, such as five matches on one small stem area (local build). The screen cannot establish physical identity for every match or exclude additional repeated plants.

!Train 0371 and validation 0557 with corresponding points on the same arrangement of plants (local build)

All 45 flagged foreground pairs were reviewed at contact-sheet resolution. The 16 cross-split cases also have individual alignment sheets showing the inlier coordinates.

| Cross-split review | Alignment sheets by training and validation ID |
|---|---|
| Pairs 1–4 (local build) | 0371 / 0557 (local build) · 0100 / 0491 (local build) · 0082 / 0482 (local build) · 0212 / 0519 (local build) |
| Pairs 5–8 (local build) | 0215 / 0523 (local build) · 0142 / 0500 (local build) · 0432 / 0575 (local build) · 0366 / 0551 (local build) |
| Pairs 9–12 (local build) | 0377 / 0554 (local build) · 0162 / 0507 (local build) · 0442 / 0544 (local build) · 0207 / 0518 (local build) |
| Pairs 13–16 (local build) | 0279 / 0535 (local build) · 0167 / 0510 (local build) · 0323 / 0564 (local build) · 0378 / 0554 (local build) |

Within-split review sheets cover pairs 1–8 (local build), 9–16 (local build), 17–24 (local build) and 25–29 (local build).

**Method.** At 812 × 620 pixels, the detector locates SIFT features whose centres lie inside the supplied foreground union after five pixels of erosion. Each image contributes at most 128 descriptors, for 71,714 in total. The search uses RootSIFT, a four-tree FLANN index and 64 search checks. The two closest matches from other frames among six returned neighbours must pass a 0.78 distance ratio. The fit removes repeated rounded locations and uses a similarity transform with a 3-pixel RANSAC tolerance. Flagging requires at least five consistent points, a bounding-box diagonal of at least 30 pixels and scale from 0.8 to 1.25. The thresholds are exploratory. [Pair statistics](evidence/plant_pairs.csv) include all attempted fits returning a transform. The [499 aligned point pairs](evidence/inliers.csv) are stored in detector coordinates for flagged pairs only.

**Use in evaluation.** Preserve all original assignments and all training views. The [foreground components](evidence/plant_groups.csv) consolidate likely repeats into 530 groups including 489 singletons. Filter `sensitivity_val == 1` for the secondary evaluation. This leaves **100 validation photographs in 97 groups** after excluding every mixed group. Use `component` from this table for group resampling. Use only frozen predictions. This subset is a sensitivity check on the existing validation data. Capture session, cultivar and biological independence remain uncertain.

## Replay

A second complete run independently regenerated all 37 files under `evidence/`. All 37 SHA-256 digests matched the first run. The check included the 16 alignment sheets, all 499 matched point pairs and both grouping methods.

Run from the Leafy AI project root, one level above `greens`. The audit uses an isolated Python 3.13 environment because NumPy versions in the audit and training environments differ. The source ZIP stays at `greens/data/raw/Bok_Choy_Dataset.zip`. A fresh output path protects existing evidence.

```powershell
uv run --no-project --python 3.13 --with-requirements greens/audit/requirements.txt python -B greens/audit/audit.py --out greens/audit/replay
uv run --no-project --python 3.13 python -B greens/audit/verify.py --evidence greens/audit/replay --training greens/runs/bok_v1/split.csv
```

[verify.py](verify.py) can also run directly with Python and no third-party dependencies. With no options it checks the stored evidence. Pass `--training greens/runs/bok_v1/split.csv` for the independent mask comparison. Hardware, image libraries and approximate feature search may affect regenerated matches. The [recorded software versions](evidence/summary.json), thresholds, point pairs and split manifest identify the reported run.

## Attribution

Yajie Yang, Qiyong He, Xiuxian Li and Min Meng (2026). [Postharvest Shanghai Bok Choy Dataset for Pre-Cutting Sorting, version 1.0](https://doi.org/10.17632/84z7hs67fm.1). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review sheets resize the source photographs, add labels, and where indicated draw the released polygon boundaries or matched points. No source image or annotation was changed in place.
