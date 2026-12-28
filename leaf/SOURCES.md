# Source and annotation ledger

All annotations use unrotated original pixel coordinates. Each rice row describes 1 visible blade. Each public row describes 1 whole plant or part of 1 whole plant. These targets differ. Do not treat bok choy or cabbage scores as individual blade accuracy.

## Rice

Selection and pair edges come from [round 2](https://github.com/Leafy-AI-90/AI/tree/eee8f7d7baeab2a1098493737a4d147fbdcab868/data/astra_outlines_round2). Source list contains 889 ricebd and 156 paddydoctor entries. All 1,045 selected JPEG files were extracted by name with ZIP entry CRC checks. Only 250 entered training or validation. Original 38 pilot rows were excluded because identifiers use another schema.

I reviewed clean contact sheets for first 160 ricebd and first 140 paddydoctor photographs in selection order. I manually placed vertices on 256 × 256 and 210 × 280 previews respectively, then reviewed magenta overlays. Regularly spaced cross sections supported coordinate entry on straight blades. Curved contours used individually placed coordinates. I retained 1 polygon per selected training or validation photograph. No automatic edge detection. Each polygon has at least 12 vertices and passes bounds and geometry checks. Coordinates scale back to original image endpoints. This is preview quality work. Thin or overlapping leaves need further review at full resolution. Other blades receive background labels. Review CSV records retained counts and explicit occlusion skip. It is not an exhaustive census of blades or rejected candidate views.

* [RiceLeafDiseaseBD v3](https://doi.org/10.17632/86s4jzj2m4.3), CC BY 4.0. Verified full source ZIP SHA256 00999f0aa30d7063fe32befefd51317b9a7cb0f8fdf0ed1e1df165eebf47110e
* [Paddy Doctor](https://paddydoc.github.io/dataset/), [Kaggle mirror](https://www.kaggle.com/datasets/musaratnamira/paddy-doctor2) lists CC BY 4.0. Original project page does not specify independent licence terms. Only required ZIP ranges downloaded. No full archive hash verified

## Public whole plants

* [Yang, He, Li and Meng, Shanghai bok choy v1](https://doi.org/10.17632/84z7hs67fm.1), CC BY 4.0. Bok_Choy_Dataset.zip SHA256 0f7bee36bddab4fcd1a35b40de8bc14d18a1ba3f35c6f397691455c650d07160 verified. Internal manifest passes 580 files and fails 575 label JSON files. Released labels use AnyLabeling pixel coordinates while dataset_info describes normalised coordinates. Original train.json and val.json supplied 460 and 115 images with 725 and 184 plant polygons. Image dimensions match label dimensions throughout. Only polygons imported. 7 non simple polygons remain flagged. All source vertices retained. Internal discrepancy unresolved
* [Yokoyama, Matsui and Tanaka, Gifu cabbage v2](https://doi.org/10.17632/5cp2dyjczk.2), CC BY 4.0. annotation.json SHA256 f5bbb6bdffc198f782288b0320aa30d1b179384a7e6176bfdf7c8ca1a780e295 verified. Download All ZIP read with entry CRC checks. 458 PNG photographs, 17,621 instances, 18,315 retained polygon parts. Omitted 62 degenerate parts. Repeated spot_number joins multipart instances. 104 non simple parts flagged. 3,852 parts extend beyond image bounds by up to about 10 pixels. Rasterisation clips at image edges

Public files retain original geometry except omitted degenerate parts. Pillow polygon fill defines raster targets for flagged shapes. Public edge_cut uses contact within 1 pixel of frame. No manual inspection of every public mask.

## PlantSeg

[Wei et al., Zenodo record 14935094](https://zenodo.org/records/14935094), CC BY 4.0. Published MD5 9458f4fb61d026df1580ce437df0b63a could not be verified because archive access returned HTTP 403. I counted answer labels across all 5 Parquet shards in [v3 mirror](https://huggingface.co/datasets/XuVV/plantsegv3/tree/6047557793fc60ef1949f647651f0101c2124e85). 11,458 unique image filenames, 115 class IDs and 114 distinct label strings. IDs 13 and 88 share bean rust. No PlantSeg image entered training.

| Label | Train | Validation | Test | Total |
|:---|---:|---:|---:|---:|
| cabbage alternaria leaf spot | 41 | 7 | 13 | 61 |
| cabbage black rot | 91 | 14 | 26 | 131 |
| cabbage downy mildew | 58 | 9 | 17 | 84 |
| broccoli alternaria leaf spot | 45 | 7 | 13 | 65 |
| broccoli downy mildew | 20 | 3 | 6 | 29 |
| broccoli ring spot | 11 | 2 | 3 | 16 |
| cauliflower alternaria leaf spot | 37 | 6 | 11 | 54 |
| cauliflower bacterial soft rot | 25 | 4 | 7 | 36 |

No label explicitly identifies choy sum, bok choy, pak choi, Chinese cabbage, mustard or kale. Related crop disease masks cannot establish performance on choy sum.
