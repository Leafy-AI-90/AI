# Leafy AI · Seven category pilot

Use private Leafy_training_pilot.zip for photos, weights, full manifests and runnable scripts. To use repository copies instead, copy scripts/rice_seven_train.py and scripts/rice_seven_check.py into extracted run7 folder as train.py and check.py. Public split table records decisions only. No deployment changes.

## What changed

I inventoried 15,701 published photo records from both sources. They contain 14,524 distinct image file hashes. This includes alternate views and does not count independent leaves. This archive contains 10,670 resized JPEG inputs at 192 × 192 pixels. It includes all 9,769 Bangladesh images and 901 RiceSeg images with filename prefix ending in 2. Other RiceSeg variants remain indexed only. Original and mask hashes refer to upstream bytes. The two models are independent pilots. Neither replaces existing Leafy weights. No RBNet, PlantSeg or partial Bangladesh masks entered pixel training.

## Photo classification

I used published image categories. I checked thumbnails for visibility, image quality and obvious repeats, without independently confirming plant pathology. Sheet numbers 0 to 8 and tile numbers in classification.csv identify all 1,035 inspected thumbnails. I withheld 341 by visual screening and 1 by additional similarity screening. Ambiguous, obscured, distant or repetitive views were common. Screening may favour easier examples. No other photos entered this run.

I used 64 bit perceptual hashes with Hamming distance up to 10 to connect similar photos, plus numeric suffix families within each RiceSeg category. Connected groups spanning different labels were set aside. This conservative filter can join unrelated images. Three Bangladesh files had orientation, missing label or box issues. Bangladesh class IDs came from label files and folders, with Healthy from its folder. YOLO coordinates never became pixel masks. Prior Bangladesh holds and all RiceSeg Blast and Brown spot records were excluded from classification. Validation used separate source and category specific blocks of 15 consecutive numeric suffixes with seed 311. Blocks approximate related photos. Plant identities were unavailable. Similar views may remain. Bacterial blight came only from RiceSeg, so source style can inflate accuracy.

Frozen ImageNet MobileNet V3 Small features, global mean and maximum pooling, linear classifier, class weighting, horizontal flips during training, 16 epochs. Results use 545 training images and 148 validation images. Overall accuracy was 96/148 or 64.9%. Macro F1 was 65.8%. Rows below show correct predictions divided by validation count.

| Source label | Training | Validation correct |
| --- | ---: | ---: |
| Bacterial blight | 38 | 8/10 |
| Blast | 93 | 15/26 |
| Brown spot | 78 | 8/20 |
| Healthy | 73 | 18/21 |
| Leaf smut | 86 | 11/24 |
| Rice Tungro | 77 | 18/21 |
| Sheath blight | 100 | 18/26 |

Classification output includes 6 false blast calls, 5 from Leaf smut and 1 from Brown spot. Review predictions.csv and classification_metrics.json. Confusion matrix rows are source labels and columns are predictions. Softmax values are uncalibrated.

## Blast segmentation

I checked 41 previously eligible RiceSeg overlays in seg_review.jpg and selected 16 for this small experiment. seg.csv records decisions. I favoured visible boundaries and withheld many examples with weak contrast, elongated edge damage, small or missing targets and similar views. Some errors may remain. Published masks use a midpoint cutoff of 128 to decode grayscale JPG labels. This cutoff applies to mask files only. Prior project traces supersede published labels where indicated. For validation I used 11 prior pilot validation pairs from the Blast category. These are distinct files and some show similar views. No reserved test set was used.

Frozen multiscale features feed a convolutional decoder with weighted binary cross entropy and Dice loss for 24 epochs. At fixed 0.5 probability cutoff, pooled pixel IoU was 45.5%, precision 52.7%, recall 77.1%. File validation.jpg shows clean input, reference in cyan and prediction in orange. RS1792 and RS1811 show background false positives. No score measures field accuracy. Results are not directly comparable with prior mixed source runs.

## Reproduce from extracted folder

Use Python 3.12 with requirements.txt. Use a working copy because training writes output weights. Run python check.py to reload and validate both checkpoints. Run python check.py PHOTO.jpg for experimental category scores and a separate binary mask. Segmentation runs regardless of predicted category. Do not interpret an outline as confirmed infection.

Run python train.py classify and python train.py seg as separate commands. Training uses classifier.pt or segmentation.pt as output only and encoder.pth as frozen input. If encoder.pth is absent, torchvision downloads its official ImageNet weights. Scripts use CPU and seed 71. Other environments may produce different rounding.

Inventory status is an initial screening outcome. classification.csv and seg.csv define actual use. published_masks holds resized grayscale annotations for 901 representatives. seg_masks holds actual binary segmentation targets. Use original source files for precise tracing. Preprocessing scripts in provenance document construction from original archives. They require source files, prior project records and layout described in provenance/NOTES.md. They are not needed to rerun training.

## Attribution

Photo and annotation sources are CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Modifications include resizing, selecting representatives, grouping, rasterizing prior traces and adding previews.

* Mohammad Mehedi Hasan Munna et al., RiceLeafDiseaseBD v3, https://doi.org/10.17632/86s4jzj2m4.3
* Prabira Kumar Sethy, Rice Leaf Disease Image Samples v1, https://doi.org/10.17632/fwcj7stb8r.1
* Kpêtchéhoué Merveille Santi Zinsou and Vinasetan Ratheil Houndji, RiceSeg 5932 v1, https://doi.org/10.17632/92jc6w6mcy.1

Encoder from torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1. Source https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth . Pretrained weights have separate terms from rice imagery.
