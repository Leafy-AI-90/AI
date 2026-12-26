# Leafy AI rice experiments

## Intended use

Research prototypes. Blast flags predict published image categories. Visual review checks image quality, visibility and obvious repeats. It cannot verify infection. Other labels may include unmarked spots or multiple conditions. Always report recall and precision with accuracy. These are exploratory validation results. No reserved test images were used. No deployment changes.

## Initial comparison

split.csv contains 2,000 training photos including 410 labelled Blast and 148 prior validation photos including 26 labelled Blast. Earlier screens supplied 545 training photos. I reviewed 2,600 additional thumbnails at 90 pixels square. I held 983, kept 162 in reserve and selected 1,455. See review.csv with sheet and tile indices. I kept eligible blast examples and sampled across comparison classes. Published source hashes, similarity groups and blocks do not cross splits. Consecutive filename blocks of 15 approximate related photographs. Actual plant identities are unknown. Near duplicates can remain. Similarity screening considers transformed hashes without changing photo orientation. Selection can favour obvious examples.

Frozen ImageNet encoders feed multiscale pooled features into class weighted kernel ridge classifiers. I chose thresholds by maximising balanced accuracy on 5 grouped training folds and selected ResNet18 using those folds. Fold results include selection bias. Validation has been reused across project experiments. Scores are uncalibrated. In predictions.csv training rows contain out of fold scores. Equal score averaging uses all 3 encoders.

| Model | Accuracy | Blast recall | Precision |
| --- | ---: | ---: | ---: |
| MobileNet V3 Small | 87.2% | 80.8% | 60.0% |
| ResNet18 | 86.5% | 92.3% | 57.1% |
| EfficientNet B0 | 87.2% | 92.3% | 58.5% |
| Mean | 88.5% | 88.5% | 62.2% |

## Area measurement

I traced visible target leaf boundaries by eye on 27 RiceSeg images and reviewed overlays. polygons.txt follows area.csv row order and uses 60 units across each image. Cyan shows selected leaf and orange shows source or previously corrected spot masks in boundaries.png. I restricted reference spots to target leaf. RS1815 has markings on another leaf. Masks are approximate, particularly on overlapping leaves and damaged edges. No photo colour threshold or predicted annotation was used.

MobileNet V3 Small frozen features feed separate convolutional decoder predicting leaf and spot masks. Training uses 16 images with flips, 32 epochs, weighted binary cross entropy and Dice loss. At 0.5 cutoff, spot percentage equals 100 times overlapping leaf and spot pixel count divided by visible target leaf pixel count. Missing leaf returns no measurement. Neither actual physical area nor unseen tissue can be inferred.

On 11 validation images pooled leaf IoU was 87.0%, pooled spot IoU 46.8%, mean absolute area error 3.63 percentage points. RS1787 estimated 7.76% versus reference 26.30%. Pale centres and multiple leaves remain problematic. Prior pilot used different reference clipping. Area model was evaluated only on selected blast labelled images. Never infer infection from predicted area alone.

## Expanded experiment

training_manifest.csv lists 10,036 distinct training photos, 1,379 with blast labels, and 371 separate validation photos, 71 with blast labels. Counts include 5,904 Paddy Doctor, 4,083 RiceLeafDiseaseBD and 49 RiceSeg training photos. I added 162 reviewed reserve photos, 1,970 further Bangladesh photos and 5,904 Indian photos to initial 2,000. No synthetic copies count toward training size.

Paddy Doctor mirror contained 10,407 labelled files. I filtered same or similar views by perceptual hash distance up to 9 and cross category matches, and compared against initial inputs. I inspected 6,516 remaining Paddy Doctor and 2,333 more Bangladesh thumbnails for gross quality, obvious repeats and visibility. These 20 by 20 sheets used tiles approximately 45 to 57 pixels wide. Many show dense fields. This screen cannot check tiny spots, confirm class labels or establish each photograph depicts a different plant. 696 holds reflect visual screening. 56 further holds reflect proximity to validation hashes. Existing Bangladesh validation blocks remain excluded from training. Paddy Doctor validation uses random 4% of candidate filename blocks before quality holds, seed 391. Exact original hashes, resized input hashes and filename blocks are disjoint across training and validation. Related field views may remain in both. Avoid claims of independence or field accuracy.

I used frozen ResNet18 and class balanced logistic regression for larger run, with same classifier type on initial 2,000 as control. Each uses its own threshold chosen by grouped training folds. Source mix differs. Paddy Doctor field scenes differ substantially from close views in earlier data. Report both validation sets separately. A positive flag means source category Blast. Neither classifier provides calibrated probabilities.

## Expansion scores

| Training count | Validation | Accuracy | Recall | Precision | Specificity | TP | FN | FP | TN |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2000 | Prior 148 | 87.2% | 88.5% | 59.0% | 86.9% | 23 | 3 | 16 | 106 |
| 10036 | Prior 148 | 84.5% | 88.5% | 53.5% | 83.6% | 23 | 3 | 20 | 102 |
| 2000 | Paddy Doctor 223 | 79.4% | 8.9% | 44.4% | 97.2% | 4 | 41 | 5 | 173 |
| 10036 | Paddy Doctor 223 | 87.0% | 95.6% | 61.4% | 84.8% | 43 | 2 | 27 | 151 |
| 2000 | Combined 371 | 82.5% | 38.0% | 56.2% | 93.0% | 27 | 44 | 21 | 279 |
| 10036 | Combined 371 | 86.0% | 93.0% | 58.4% | 84.3% | 66 | 5 | 47 | 253 |

I also checked sensitivity to similar field views after fitting. For each Paddy Doctor validation photo I measured closest training perceptual hash distance within source. These overlapping subsets can differ in difficulty. No model tuning used this check.

* Distance above 10 bits, 222 images, accuracy 86.9%, recall 95.5%, precision 60.9%
* Distance above 12 bits, 157 images, accuracy 86.6%, recall 93.5%, precision 60.4%
* Distance above 14 bits, 92 images, accuracy 84.8%, recall 95.0%, precision 59.4%
* Distance above 16 bits, 21 images, accuracy 85.7%, recall 100.0%, precision 57.1%

GitHub contains scripts and results. Run scripts from companion Leafy_blast_training.zip with manifests, checkpoints and data.

## Alternative cutoff

After seeing false alarms at primary setting I explored another operating point. I chose its numeric cutoff solely by maximizing F1 on grouped training predictions. This is post hoc exploratory analysis on reused validation data. Both flags come from same expanded ResNet18 classifier. See f1.json for separate validation groups. No independent test score exists.

| Flag | Accuracy | Recall | Precision | False positives | Misses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanded, balanced accuracy cutoff | 86.0% | 93.0% | 58.4% | 47 | 5 |
| F1 cutoff | 92.5% | 84.5% | 77.9% | 17 | 11 |

F1 cutoff accuracy reached 92.6% on original validation and 92.4% on Paddy Doctor. Training fold recall at this cutoff was 67.6%, so performance could vary considerably on fresh plants. Validate both settings on independently photographed leaves before choosing one for field use.

## Running locally

Use Python 3.12 from extracted directory with dependencies in requirements.txt. First use downloads ImageNet weights through torchvision. Run in working copy since training scripts overwrite outputs.

```
python predict.py photos/RS1787.jpg
```

This writes leaf.png and spot.png for one input. Use correctly oriented photos. Predictions use 192 by 192 inputs. Area prediction runs independently even if classification is negative. Check masks before interpreting any percentage.

```
python extract.py mobile resnet18 efficientnet_b0
python classify.py
python bdextract.py resnet18
python resextract.py resnet18
python expand.py
python precision_mode.py
python similarity.py
python outline.py
python area.py
```

Included pdfeatures.npy contains fixed encoder features for Paddy Doctor in pdpool.csv order. To reconstruct from source images, obtain paddy-disease-classification.zip from https://huggingface.co/datasets/henrydz/paddy_disease/resolve/main/paddy-disease-classification.zip and run following before expansion. Check applicable source terms. This archive omits Paddy Doctor image files. Recreated thumbnails use sheet numbers 0 through 16. Bangladesh sheets in bdreview use filenames 00 through 05 corresponding to 20 through 25 in bd_review.csv. Hash audit requires original resized inputs.

```
python paddy.py paddy-disease-classification.zip
python screen.py
python prep.py
python audit.py
python pdextract.py resnet18
```

## Attribution

Following Bangladesh and RiceSeg sources are CC BY 4.0 https://creativecommons.org/licenses/by/4.0/ . Modifications include resizing, selecting representatives, grouping, rasterizing prior traces and adding previews.

* Mohammad Mehedi Hasan Munna et al., RiceLeafDiseaseBD v3, https://doi.org/10.17632/86s4jzj2m4.3
* Prabira Kumar Sethy, Rice Leaf Disease Image Samples v1, https://doi.org/10.17632/fwcj7stb8r.1
* Kpêtchéhoué Merveille Santi Zinsou and Vinasetan Ratheil Houndji, RiceSeg 5932 v1, https://doi.org/10.17632/92jc6w6mcy.1

Encoder from torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1. Source https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth . Pretrained weights have separate terms from rice imagery.

Additional encoders from torchvision ResNet18 and EfficientNet B0 use IMAGENET1K_V1. Paddy Doctor imagery by Paddy Doctor team, https://paddydoc.github.io/dataset/ and https://doi.org/10.21227/hz4v-af08 via henrydz mirror above. Additional source terms apply separately. I used labelled training JPEGs only and extracted features from resized copies.
