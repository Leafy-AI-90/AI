# Photo-only rice blast review

**45 partial spot annotations from 513 compact photos.** These are AI visual traces of visible marks on source-labelled photos. They have no expert or laboratory confirmation. They cannot support full-image accuracy or lesion-area estimates.

| User archive within Files.zip | Indexed | Screened on contact sheets | Reviewed at compact size | Traced |
|---|---:|---:|---:|---:|
| PhoneSmall1A | 121 | 121 | 0 | 0 |
| PhoneSmall1B | 121 | 121 | 0 | 0 |
| HasanSmall1 | 271 | 271 | 66 | 45 |

The phone previews show wide field scenes with little detail on individual marks. I held those images out. I selected 66 Hasan close-ups by eye for visibility and variety. I excluded 21 for ambiguous outlines, confluent marks or suspected repeat views. The first pass supplied 25 traces. The second added 20 visually distinct close-ups from 36 reviewed. The first manifest is retained in review/manifest_first25.csv. Of 513 photos, 468 have no usable pixel annotation here. Keep them unlabelled at pixel level. All 513 preview files have distinct SHA-256 hashes and match the compact hashes supplied. Near duplicates and repeated views are possible. Group by source and check against existing originals and splits before use.

## How to use

- Read manifest.csv. All paths are relative to this directory. Only rows marked partial_visual_trace have masks. The label column refers to the source image.
- Each trace uses two manually chosen polygons in polygons.json. The first encloses one visible mark, the second an adjacent patch of tissue appearing clear. Coordinates are flat x,y pairs in preview pixels from the top left, x right and y down.
- Use valid PNGs to gate supervision. At valid=255, mask=255 marks a visible spot and mask=0 marks selected clear tissue. At valid=0 ignore the pixel, including other marks. Use nearest-neighbour resizing for both label rasters. There are 38,825 spot and 38,694 clear pixels across 45 photographs. This selection favours visible marks.
- review/overlays.png and review/overlays2.png show all 45 checks with spot edges in pink and clear patches in cyan. I checked these overlays and repositioned clear patches for 26, 134, 231 and 277. The review folder also contains six contact sheets and eleven coordinate grids. Boundaries are approximate at up to 448 pixels on the long side.
- Rebuild from this directory with Python, NumPy and Pillow. Run inventory.py against the original Downloads/Files.zip, then grid.py and rasterize.py. verify.py checks the written files.

## Attribution

Both collections are Mendeley Data deposits under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). No journal figures were annotated here. The supplied previews were resized and JPEG compressed before receipt. This review preserves their bytes and adds separate annotations. Original metadata and notices are in sources/.

- [Rice Leaf Bacterial and Fungal Disease Dataset, v2](https://doi.org/10.17632/hx6f852hw4.2) by Mehedi Hasan, Sonia Khatun, Md. Abu Raihan and Abdul Hasib Uddin. All 45 traces come from this collection.
- [Rice Leaf Disease Dataset, v2](https://doi.org/10.17632/z4hx2v3ywc.2) by Devchand Chaudhari. Screened only.

