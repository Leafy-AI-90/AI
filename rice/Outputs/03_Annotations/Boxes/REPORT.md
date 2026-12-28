# Bangladesh blast-labelled previews | Annotation pass 1

**35 partial annotations are ready for local split review.** ready_partial.csv (local) contains one reviewed visible mark per photograph. Use only the pixels with ignore mask **0**. The rest of the leaf, other lesions, uncertain boundaries and the surrounding scene are unknown. These are AI-assisted visual annotations on compressed previews. There has been no independent human, clinical or diagnostic verification. No training or evaluation was performed.

Reviewed comparison (local) shows original and labelled crops, pink for retained mark interiors and cyan for reviewed background. The 13 HOLD crops have no valid pixels. All records (local) includes every preview, its box file, provenance, verification hashes, review decision, orientation scores, review sheet and grouping hints. Paths are relative to this folder.

## Inventory and decisions

| Check | Count |
|---|---:|
| Preview rows / unique preview SHA-256 values | 1,326 / 1,324 |
| YOLO class 0 boxes / boxes with a retained candidate component | 4,844 / 1,884 |
| Photos with a nonempty pseudo-label / empty pseudo-label | 1,082 / 244 |
| Detailed visual crop reviews / redrawn partial masks / visual holds | 48 / 35 / 13 |
| Other candidate holds / empty holds / duplicate holds | 1,032 / 244 / 2 |
| Reviewed foreground / reviewed local background pixels | 5,306 / 6,364 |
| Remaining photos with all pixels ignored | 1,291 |

All eight BoxesSmall ZIPs were read in memory from the supplied Files.zip. Every 384×384 compact JPEG matches its listed SHA-256. The original hashes are supplied metadata. No original-resolution image was retrieved. Every source box count and normalized extent was checked. BD0504 has no boxes and no supervision. BD0784 duplicates BD0773, and BD0839 duplicates BD0828. All four are withheld. Differences in candidate pixels on duplicate photographs reflect slightly different boxes.

## What was checked

1. The initial source sample (local) revealed misalignment. All previews have EXIF orientation 1 or no orientation tag. The CPU procedure tests 0°, 90°, 180° and 270° clockwise rotations of box coordinates, leaving photo pixels fixed. For each box it scores warm red-minus-green contrast and local darkening, extracts connected components, fills enclosed holes and checks area, containment, center displacement and nearby green tissue. Box coordinates guide the search only. The code rejects filled box regions. All output masks were reloaded and checked for binary values, dimensions and absence of a filled selected-orientation box.
2. A mean of up to four best component scores ranks orientations. Scores below 0.14 or a lead below 0.075 trigger ambiguity. Of 1,326 rows, 547 are ambiguous, including BD0001. Tentative remaining orientations are 518 at 0°, 36 at 90°, three at 180° and 222 at 270°. This is a geometric hypothesis per photo. It may fail where marks repeat or leaves cross. Never use the scores as calibrated probabilities. 67 overview sheets (local) place proposed cyan boxes beside magenta candidate outlines. Question marks flag ambiguity. All are programmatically screened. Detailed visual review was restricted to the selected subset.
3. Zoom sheets (local) 1–6 include full-photo context, a 64×64 crop enlarged 4× with coordinate ticks and the candidate contour. Selection favored large, clear components and separated source numbers. This is a biased review set. I examined all 48, traced the accepted interiors by hand in local coordinates and recorded a small visible leaf background rectangle for each in decisions.txt (local). Ambiguous clusters, creases, occlusion and low contrast were held. The final masks differ from the automatic masks. A one-pixel erosion with a 3×3 square excludes uncertain rims. Reviewed negatives avoid both the outline and a two-pixel margin. The final crop atlas was visually rechecked.
4. Similarity screening (local) flags 448 pairs and yields 1,074 connected groups at normalized RGB correlation ≥0.92 on 24×24 mean-centered previews under rotations and reflections. The 35 accepted photos occupy 35 distinct groups, with maximum mutual correlation 0.793. Seven have related previews outside the accepted set. Keep all related views together. IDs and similarity groups cannot establish independent plants or sessions. Split remains unassigned. Compare against preserved evaluation sources before fitting. No cross-collection clearance is implied.

## Mask contract

- `photos/` contains the supplied compact JPEG bytes. `pseudo/` contains exploratory binary pseudo-labels for all previews, including empty placeholders. No pseudo-label alone authorizes exposure as a training target.
- For `quality=reviewed_partial`, `mask` points to `reviewed/` (255 for reviewed core), and `ignore_mask` points to `ignore/` (255 for unknown). Only pixels where `ignore_mask==0` count. There the target is `mask==255`. For every hold, `ignore_all.png` excludes the entire photo. Do not infer background from empty masks. Preserve alignment with nearest-neighbor mask transforms. Exclude ignored pixels from every loss, metric and sampling denominator.
- Pixel coordinates are zero-based in the original preview frame. Crop origin plus local x,y gives preview x,y. Polygon vertices use PIL rasterization. Background rectangles exclude the far x,y bounds. Source box lines are one-based. No mask describes the entire photo. The partial interiors are unsuitable for full-boundary IoU, physical-size claims or pathogen identification.

## Reproduction

From this folder using the existing CPU environment, run the commands in order. They regenerate local artifacts. The private Files.zip stays in Downloads. The visual decisions are fixed inputs. checks.json (local) records counts from the last mask verification.

```powershell
$env:PYTHONPATH=(Resolve-Path ../../../RicePilot/Training/.deps).Path
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$python=(Resolve-Path ../../../PostTraining/.venv/Scripts/python.exe).Path
foreach ($step in 'source.py','segment.py','review.py','finalize.py','similarity.py') {
    & $python -B $step
    if ($LASTEXITCODE) { throw $step }
}
```

Source credit per bundled BoxesSmall notices — Mohammad Mehedi Hasan Munna et al., [RiceLeafDiseaseBD v3](https://doi.org/10.17632/86s4jzj2m4.3), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The supplied previews were resized and JPEG compressed upstream. New derivatives here comprise crops, contour sheets, candidate masks, assisted visual traces and ignore masks. No data was uploaded or published.
