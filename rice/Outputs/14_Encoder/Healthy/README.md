# Healthy rice photos for the encoder comparison

**86 new training photos** were screened and selected. The primary comparison adds 54 unused RiceLeafBD photographs (local) to 132 previously screened photographs (local). The separate continuation adds 32 newly acquired field photographs (local). This yields 186 and 218 distinct healthy-labelled files respectively. These counts exclude every generated transformation. The publisher label applies to the photo. It cannot guarantee that all visible leaves are disease-free.

| Input | Selection | Training role |
|---|---:|---|
| Previous RiceLeafBD | 132 | Main comparison and continuation |
| Additional RiceLeafBD photos (local) | 54 | Main comparison and continuation |
| AACS field photos (local) | 32 | Continuation only |
| Existing supervised records | 259 | 71 blast, 93 brown spot, 95 user-approved |

## How photographs were selected

**RiceLeafBD.** The [previous source audit](../../12_Augmentation/Healthy/README.md) verified 834 JPEGs in Normal_Leaf. The publication lists 923. The new selection reused that archive, without duplicating original files on disk. From the previously unused photos, excluded held visual cases, prior training views, repeated similarity groups and close timestamps. Greedy selection required eight seconds between selected capture names and maximum transformed correlation below 0.85. The earlier 132 used ten seconds. The eight-second rule produced 88 candidates compared with 57 at ten seconds. This choice trades time separation for additional views within the same training split.

AI thumbnail review of sheet 1 (local) and sheet 2 (local) withheld 34 due to possible damage or flecks, seed heads, distracting hands, exposure or blur. The remaining 54 have maximum correlation of 0.8438 with the joint shortlist and 0.8749 with prior project images. Per-photo review (local).

**AACS field collection.** The [pinned public repository](https://github.com/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification/tree/b0fedea3cf0e5da17d735d89620e7d5a0613df6c) lists 653 files in healthy_rice_leaf/images. Excluded 466 named augmentations and 58 remaining photos outside its training split (local). Downloaded only the other 129 JPEGs, totalling 229,083,465 bytes. All lengths and Git blob identifiers matched the pinned tree (local). There were 127 unique SHA-256 values.

- First (local) and second (local) sheets show all 129. Camera timestamps within eight seconds or transformed image correlations at least 0.90 linked files into 52 groups. Excluded one entire seven-photo group for high prior-source correlation. Inspected a larger view (local) of 40 possible representatives. Selected one member from each of 32 groups, excluding ambiguous marks, redundant views and distracting backgrounds. All decisions (local).
- Maximum selected correlation was 0.7969 within the new field photos and 0.8283 against the combined reference pool, rounded upward. EXIF dates were 2 October 2023 for 15 selections and 6 October for 17. Several show multiple plants and rice panicles. The class label rests on the source and visual review only. No additional field file was counted as a manually reviewed lesion mask.
- The repository credits an upstream [Kaggle data collection](https://www.kaggle.com/datasets/anshuhlm257/rice-disease-dataset/data). Direct Kaggle metadata access returned HTTP 403. Attribution and reuse rely on the repository's explicit dataset statement (local) and licence (local). Similar dates and filenames may indicate lineage shared with earlier Hasan material. No claim of independent plants, collection sites, unmodified camera provenance or undisclosed augmentation absence is warranted.

## Leakage and ordering

[Audit implementation](audit_manifest.py) · Protected splits (local) · Primary training manifest (local)

Exact comparisons found zero training matches across 30 development, 48 segmentation, ten quarantined, 22 sealed, 894 screen and 86 unique Makeni records, including the 23 external evaluation representatives. Reserved-test checks used hashes only. The new field photographs were also checked against the earlier 10,555 project hashes, 4,994 accessible project image descriptors, 834 RiceLeafBD normal images and 86 Makeni photos. Visual similarity used centred grayscale correlation at 24 × 24 with eight square symmetries. External comparisons were strictly for duplicate protection. No predictions entered photo selection. Crops, related plants and weakly similar views may evade these checks.

The [main dataset](../Training/refine.py) preserves the 259 supervised rows and corresponding cache order, then appends the 132 and 54 healthy rows. I checked the logged manifest, all healthy file digests and the recorded input manifest hash. The [continuation](../Training/continuation.py) appends 32 EXIF-oriented photographs after row 445 and validates the additional manifest hash. All 477 combined IDs and file hashes are distinct.

## How original and augmented examples differ

Six main examples across epochs (local) · 32 continuation transforms (local) · [Training protocol](../Training/protocol.md)

Training generates a view from each photo in memory. Healthy samples receive a quarter-turn rotation, optional horizontal flip, a crop of 434–512 pixels resized to 512, exposure gain 0.87–1.13, gamma 0.88–1.12, per-channel gain 0.945–1.055 and a 15% chance of mild blur. Image and mask geometry are synchronized on supervised records. Healthy rows are separated by index before mask or teacher access. Only supervised samples use those references.

The schedule replay allocated one exposure per ID per epoch, 445 × 3 total per main arm including 558 healthy views. The secondary schedule adds one 477-photo pass per arm including 218 healthy views. Each continuation starts from the selected main checkpoint, which may predate the final main epoch. The first completed FT epoch logged 445 distinct input pixel hashes including 186 healthy views. I independently replayed 18 main and all 32 field transformations from the deterministic code. These are schedule and input checks. Final exposure counts and model selection belong to the completed training logs. A continuation changes both the examples and training duration.

## Credits and file integrity

- Md Nafijul Islam, Md Nayeem Hasan Habib, Sojib Hasan and Mayen Uddin Mojumdar. [RiceLeafBD v1](https://data.mendeley.com/datasets/sjkptpgv79/1), Mendeley Data, 2026.
- Dataset Contributors, [Rice Leaf Disease Classification Dataset](https://github.com/ai-agriculture-circuits-and-systems/rice_leaf_disease_classification), 2025. Distributed by ai-agriculture-circuits-and-systems with the [upstream source](https://www.kaggle.com/datasets/anshuhlm257/rice-disease-dataset/data) credited above.

Both source records state [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve attribution, links, licence and change notices when sharing. Original bytes are retained. Display sheets resize, arrange, caption and apply EXIF orientation where appropriate. The augmentation previews also show the training transformations described above.

| Frozen manifest | SHA-256 |
|---|---|
| train.csv | f5dd25e50c8625f1371f9edcbf7568a3097d564f1e43e2fc34c9af1101d8b6f5 |
| train_extra.csv | ddbf2076af9632d797b420f850a144e935b54eb5256916b22747f8bf48829c97 |

Run audit_manifest.py from this folder with the project Python environment and Outputs/12_Augmentation/Healthy/Code on PYTHONPATH. Data preparation scripts use the same helper path. Every photo path in the training manifests is relative to Outputs.
