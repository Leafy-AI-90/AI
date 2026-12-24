# PlantVillage and PlantDoc in Leafy AI

## What is copied, and what belongs in Git?

Keep one local download of each dataset inside the project. Do not copy its
images into Git commits, fork the dataset into this code repository, or commit
another repository's `.git` folder. The archives are ordinary local data files.
They remain under `.gitignore`; only code, provenance and small summaries are
published to GitHub. Git LFS or DVC can be added later if you need to distribute
your own versioned dataset, but neither is needed for these upstream downloads.

```text
<repository root>/
  data/
    sources.json                 # tracked: pinned upstream revisions and provenance
    dataset-summary.json         # tracked: counts, audit and archive checksums
    raw/                         # ignored by Git
      plantvillage/
        images.zip               # author-hosted archive; loader uses color only
        leaf-map.json
        upstream_train.txt
        upstream_test.txt
        SOURCE_README.md
        download-receipt.json
      plantdoc/
        images.zip               # cropped classification dataset
        LICENSE.txt
        SOURCE_README.md
        download-receipt.json
    processed/                   # ignored by Git; reproducible split records
      plantvillage.csv
      plantdoc.csv
  models/weights/                # ignored pretrained checkpoints
  runs/                         # ignored future experiment outputs
```

The PyTorch loader reads images directly from the ZIP archives. There is no need
to unzip tens of thousands of files or maintain a second extracted copy. It does
not execute any upstream dataset loading scripts. The PlantVillage author archive
contains other image variants too; only color images enter our manifest.

To recreate the data from the pinned sources:

```bash
python scripts/download_datasets.py
python scripts/prepare_datasets.py
python scripts/check_dataset_batches.py
```

## How to train with them

Use PlantVillage for image-backbone pretraining, then optionally fine-tune on
PlantDoc's **training** portion for field-image adaptation. Validation is carved
from each training portion. Keep the test portions out of training and tuning.
If you train on PlantDoc, do not describe its training images as an unseen
external benchmark. To measure pure PlantVillage-to-PlantDoc transfer, freeze the
PlantVillage model first and evaluate on a reviewed overlapping label mapping.

```python
from torch.utils.data import DataLoader
from leafy_ai.datasets import ArchiveDataset
from leafy_ai.vision import image_transform, load_backbone

root = '.'  # run from repository root
train = ArchiveDataset(root, 'plantvillage', 'train', image_transform(training=True))
valid = ArchiveDataset(root, 'plantvillage', 'validation', image_transform())
loader = DataLoader(train, batch_size=16, shuffle=True, num_workers=0)
model = load_backbone('efficientnet_b0', 'models/weights', num_classes=len(train.classes))
```

For PlantDoc adaptation, keep the learned feature extractor and replace/retrain
the final layer for `len(plantdoc.classes)`. Class indexes are dataset-specific;
do not concatenate these datasets or reuse classifier labels by numeric index.
The current archives have 38 PlantVillage labels and 28 PlantDoc folder labels.
No automatic disease-name equivalence or five-class Choy Sum mapping is assumed.

These are RGB disease datasets. They do not supply your paired 18-band spectra,
transmission measurements, or independently established Choy Sum N/Fe/Xcc labels.
They can train the image branch; they cannot by themselves train or validate
your spectral/fusion models or establish nutrient-deficiency performance.

## Split audit

Actual archive counts: 54,305 PlantVillage color images and 2,578 PlantDoc images.
These differ from headline paper counts; the installed archive and its checksums
are the reproducibility reference. Every selected image decoded successfully.

| Dataset | Train | Validation | Test | Quarantined |
|---|---:|---:|---:|---:|
| PlantVillage | 34,704 | 8,602 | 10,999 | 0 |
| PlantDoc | 1,855 | 461 | 226 | 36 |

Known leaf groups, duplicate file hashes and source filenames are kept together.
If a group touches the upstream test split, the group goes to test, never train.
This moved 290 originally training PlantVillage images and 3 PlantDoc images into
test to avoid known overlap. Validation uses a deterministic 20% of the remaining
training groups, stratified by label. Conflicting-label groups are quarantined;
PlantDoc same-basename grouping is conservative and may exclude unrelated photos
with generic identical filenames. Review the local CSV before relaxing it.

PlantVillage leaf metadata matched 40,490 images; 13,815 use filename fallbacks.
PlantDoc has no verified plant IDs. This is not proof of full plant independence:
near-duplicates, altered copies, and undocumented related crops require further
review. Exact PlantDoc test hashes were also checked against PlantVillage
train/validation; no additional overlap groups were found. Full cross-dataset
near-duplicate auditing is still required before combined-data experiments.

## Attribution and licensing

- PlantVillage: [author's GitHub repository](https://github.com/spMohanty/PlantVillage-Dataset)
  and [author-hosted download](https://huggingface.co/datasets/mohanty/PlantVillage).
  Cite Mohanty, Hughes and Salathe (2016), DOI `10.3389/fpls.2016.01419`.
  The author's dataset card labels it CC-BY-SA-3.0, but the GitHub repository has
  no standalone data license and its loader calls the license an assumption.
  Retain provenance and confirm terms before redistributing images.
- PlantDoc: [author's cropped classification repository](https://github.com/pratikkayal/PlantDoc-Dataset).
  It specifies CC-BY-4.0; the downloaded copy retains its license and README.
  Cite Singh et al. (2020), DOI `10.1145/3371158.3371196`.

The repository's MIT license covers our code, not these third-party datasets.
Only metadata and setup code are published; dataset images stay local.

## Rice segmentation

[Photo samples](https://doi.org/10.17632/fwcj7stb8r.1) by P K Sethy and [RiceSeg masks](https://doi.org/10.17632/92jc6w6mcy.1) by K M S Zinsou and V R Houndji use CC BY 4.0. [Transfer pilot](rice_transfer.md) uses resized images, binary masks and visual overlays. [Review records](../data/rice_refinement.csv) contain approximate polygons traced on resized training photos. Retain attribution and identify modifications.

## External rice images

Keep photos, annotations and checkpoints local. Treat collection labels as source claims. None of these files establish tissue chemistry or physical spot diameter.

* X. Yang, C. Jin et al., [RBNet preview](https://huggingface.co/datasets/little-king/RiceBlast-Lesion-Segmentation/tree/e3bf9653ce635f9f32fda84c66410feb552cc3ff), CC BY 4.0. Use lesion pairs under `datasets/`. Separate COCO annotations describe whole leaves.
* Wei et al., [PlantSeg](https://doi.org/10.5281/zenodo.17719108), CC BY NC 4.0. Local subset uses rice blast records from [XuVV/plantsegv3](https://huggingface.co/datasets/XuVV/plantsegv3). Mirror contents can differ from published versions. Restrict to noncommercial research and check original image rights.
* M. M. Hasan Munna et al., [RiceLeafDiseaseBD v3](https://doi.org/10.17632/86s4jzj2m4.3), CC BY 4.0. Blast folder uses YOLO class 0 despite upstream README listing 1. Preserve raw labels and isolate as single category pending verification. Boxes cannot supply pixel boundaries. Keep any traced crops with parent photos.
* M. Hasan et al., [Rice Leaf Bacterial and Fungal Disease Dataset v2](https://doi.org/10.17632/hx6f852hw4.2) via [AgML](https://huggingface.co/datasets/Project-AgML/rice_leaf_bacterial_fungal/tree/93ebe1ce70883e140a4387622231a59b85598add), and D. Chaudhari, [Rice Leaf Disease Dataset v2](https://doi.org/10.17632/z4hx2v3ywc.2), CC BY 4.0. Image labels only. Local copies remove camera metadata, omit exact repeats in Hasan and resize Chaudhari previews.
* Liang et al. (2019), [Figure 1](https://doi.org/10.1038/s41598-019-38966-0), CC BY 4.0. Reference panels only. Crops may share parent images.

### Validation procedure

Use extracted Rice_masks.zip or supply equivalent local `masks.csv`. Required columns are `id,source,split,image,raw_mask,binary_mask,image_sha256,mask_sha256`. File paths are relative to dataset root. Hash original photo and raw mask bytes with SHA256. Encode nonzero mask pixels as 255, all others as 0. Raw foreground codes include 1, 82 and 255. Preserve original partitions. RB uses train, valid and test. PS uses train, validation and test.

```bash
python scripts/rice_external.py data/raw/external runs/rice_pyramid runs/rice_external/validation.csv
```

Only source validation rows enter inference. Script uses one view, checkpoint threshold, square 256 pixel inputs and 128 pixel evaluation masks. Pooled IoU uses summed pixel counts. Output must be new. Never tune on these diagnostics. Source splits lack verified plant identifiers and may contain related scenes. Check near repeats across sources before fitting. Reserve independent plants for formal evaluation.
