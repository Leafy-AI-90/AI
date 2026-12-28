# Paddy Doctor field review

196 unapproved candidates from the Project AgML labeled train split. No model training, inference, split assignment, masks or label approval. All 480 × 640 JPEG files preserve the downloaded image bytes. The project team downsampled field photos for distribution. These are neither camera-resolution files nor generated or locally augmented examples.

## Attribution and rights

Petchiammal A, Briskline Kiruba S, D. Murugan and Pandarasamy Arjunan. *Paddy Doctor: A Visual Image Dataset for Automated Paddy Disease Classification and Benchmarking*. [IEEE DataPort, 2022](https://doi.org/10.21227/hz4v-af08) and [CODS-COMAD 2023 conference paper](https://doi.org/10.1145/3570991.3570994). The registry lists Pandarasamy Arjunan as depositor/creator. The author list follows the archive citation and [paper](https://arxiv.org/abs/2205.11108).

The [DataCite DOI record](https://api.datacite.org/dois/10.21227/hz4v-af08) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain author credit, source links, license and any changes when sharing. DataCite.json preserves that source record. The [Project AgML mirror](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification) cites this DOI without its own license field. The stated license comes from the original DOI. Image equivalence to the full IEEE archive was not independently verified.

The [project team](https://paddydoc.github.io/dataset/) describes field capture near Tirunelveli, Tamil Nadu, India and agricultural officer assistance with image labels. The published collection has 16,225 photos across 13 classes. This acquisition uses the 10,407-image, 10-class AgML training release. The class normal is code 8 in AgML.json. No competition test records were used.

## Evidence and selection

- AgML revision e7cd4e729b637a24d3b66fbf3cf2ead4761d5c33. Downloaded train-00001-of-00002.parquet, 416,410,458 bytes. SHA-256 matched the publisher LFS object in shard.json, 7dee37a3fe7def24ff48b9bc5c9b71cd285e2bffc8998b083921c397a61f100f. This shard alone contains the full 1,764 normal records advertised in the card.
- All 1,764 image names exactly matched the normal subset of [this public train.csv copy](https://github.com/Muhammmadfakharulhasnain/CNN-Multiclass-Classification/blob/main/train.csv), SHA-256 5f5805d18801db3dfb10458968eee81373c48f80b40f1c7aa78aa214d9ee6bd6. This second copy supplied variety and age for sampling. It does not independently establish health. Five entries reported age 82, beyond the paper's 40–80 day range, and were excluded.
- Selected 160 across 16 remaining variety and age groups using quotas weighted by square root of group size, favoring contrast, edge detail and differences in color and spatial brightness. Screened thumbnails and excluded ten visually similar or strongly tinted cases. The resulting 150 cover ADT45 (115), Ponni (27), RR (5) and Onthanel (3). This is a purposeful sample from one collection.
- Candidates (local) join to source evidence (local) by id. shard_row starts at zero in the second shard. sha256 covers the released JPEG bytes and rgb_sha256 covers decoded RGB pixels in row order. All selected files decoded. Both sets of 196 hashes are unique within this batch.

## IoT archive overlap

Normal comparison (local) compares A0001–A0100 from the [IoT collection](https://doi.org/10.5281/zenodo.21140529) with all 1,764 normal images. A nearest neighbor alone does not imply a match. We used Pearson correlation on aligned 60 × 80 grayscale thumbnails, then compared the nearest JPEG at full RGB resolution. A strong match required thumbnail correlation above 0.99 and RGB correlation at least 0.998. All inputs were 480 × 640. The reported RGB error is average absolute channel difference on a 0–255 scale.

48 pairs met both thresholds. Their full RGB correlations ranged from 0.99887 to 0.99991. Mean absolute errors ranged from 0.531 to 1.866. All 48 differ in file and pixel hashes, consistent with re-encoding. A0014 and A0020 correspond to F0001 and F0003. We added the other 46 verified AgML records as F0151–F0196, preserving the same sourcing and checks as F0001–F0150. This brings the Field set to 196 images across ADT45 (155), Ponni (32), RR (6) and Onthanel (3). Every Field image is from AgML. No IoT image was copied into Field. Keep only the Field version of each matched scene in the review pool.

All-class comparison (local) screens all 100 IoT photos against all 10,407 labeled AgML training images. The additional shard train-00000-of-00002.parquet matched its publisher LFS SHA-256 7ff6eae00a1981b6ba78c429b015af77bdcc3e3334a65fab9f5b506253cb89cd (shard0.json). All 10,407 filenames and labels agreed with train.csv. We compared grayscale thumbnails at 30 × 40 using the original, horizontal flip, vertical flip and 180-degree orientations, without saving transformations. Only the same 48 normal matches exceeded 0.985. No disease match exceeded that screen. The nearest disease column describes a numerical neighbor only.

In visual comparisons, A0058 and A0064 resemble shifted views of scenes labeled hispa in 102355.jpg and 107658.jpg respectively. These are plausible scene overlaps, with full RGB correlations of 0.889 and 0.762. The third highest disease neighbor, A0084, did not show a clear scene match. These observations do not establish a diagnosis. Withhold the remaining 52 IoT files because their provenance remains unresolved. The overlap means the two archives cannot serve as independent cohorts.

## Review limits

Dense canopies, overlapping leaves, seed heads, yellowing, soil, glare and shadows occur here. The label covers the photograph. It cannot rule out small lesions or establish pathogen status on individual leaves. Inspect at distributed resolution before accepting any empty mask. Similar fields or bursts can persist after exact deduplication. Group related scenes and check against prior training and held-out images before assigning any split.
