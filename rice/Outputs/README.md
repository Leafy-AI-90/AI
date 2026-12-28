# Leafy AI | Rice blast image pilot

Vet 107 draft cases (local) · [Outline findings and checks](25_Draft_Review/README.md)

[Vetted training results](24_Vetted_Training/README.md) · Trace 92 regions (local) · Check 15 blast photos (local)

[False alarm audit](22_FP_Review/README.md) · Review 194 regions (local) · [Joint challenge](21_Joint_Challenge/README.md) · [Multileaf experiment](20_Multileaf/README.md) · [Single-leaf and historical review](19_Single_Leaf/README.md) · [Healthy photo review](18_Healthy_Review/README.md) · Open gallery (local) · [Multiscale comparison](17_Multiscale/README.md) · [Diagnosis](16_Diagnosis/README.md) · [Boundary comparison](15_Boundaries/README.md) · [Encoder comparison](14_Encoder/README.md) · [Hard-negative study](13_Hard_Negatives/README.md) · [Augmentation study](12_Augmentation/README.md) · [Suppression benchmark](11_Suppression/README.md) · [Round 2 comparison](10_Round2/README.md) · [First reviewed runs](09_Reviewed/Results.md) · Second annotation review (local) · [Small-lesion audit](08_Small_Lesions/README.md)

## Prior pilot

25 December 2026 · PyTorch on CPU · SegFormer B0 with a custom Pyramid decoder

**Best mask overlap in this comparison** — Full encoder and decoder fine-tune (local), 32.50% pooled IoU. The previous model (local) reached 29.29%. The 95-photo variant (local) reached 29.95% and gave fewer alerts on healthy-labelled photos. All three are research checkpoints. No field diagnosis or deployment is justified.

[Read the benchmark](01_Report/Benchmark.md) · [Journal and dataset credits](01_Report/Journals.md) · See traced photos (local) · See model mistakes (local)

## Why the earlier run added 24

A file can identify a diseased leaf without saying which pixels show symptoms. A box usually covers clear tissue as well as the spot. Treating the whole rectangle as diseased would teach the model incorrect boundaries.

| Additional material | Distinct images | What was available |
|---|---:|---|
| Published image and mask pairs | 98 | 62 training candidates by split, 14 external validation, 22 reserved test |
| Bangladesh previews with boxes | 1,324 | 1,326 files including two duplicate entries |
| Photo-level labels | 513 | 271 close-ups and 242 wide views |
| Total | 1,935 | 1,837 lacked pixel masks |

Of the 62 train-split pairs, 21 failed the initial eligibility screen. The next review held 17 of 41 for similarity, overlays, ambiguous edges or source separation. It retained 24 PlantSeg masks. Those 24 joined 47 existing blast-labelled images. The previous training pool also included 93 brown-spot images to discourage confusion.

**New annotations** — The team drew 45 partial labels from the photo set and 35 from the boxed set. I traced 22 more from a newly acquired dataset and kept 15 after checks. That gives 95 usable partial labels, of which 80 came from the original 1,935. The full-coverage run therefore has 104 accepted training photos from those 1,935 across the old and new pools. The 1,082 automated proposals were never fed in as ground truth.

## How the model learns

1. A photo is paired with a pixel map. On partial labels, pink marks a visible spot and cyan marks clear tissue. The rest contributes no direct label error.
2. The **encoder** extracts patterns at four scales. The **Pyramid decoder** combines those features with local colour detail to predict a probability at each pixel.
3. A loss function compares the prediction with the labelled pixels. PyTorch computes how each adjustable weight affected the error. The **AdamW optimizer** updates those weights. It is a training tool. Only the encoder and decoder run when predicting on a new photo.
4. A separate development set determines the saved epoch and cutoff. The benchmark uses the same photos and scoring definitions for every saved model.

## Folder map

| Folder | Contents |
|---|---|
| [01_Report](01_Report/) | Findings, journal list, data usage and limits |
| [02_Sources](02_Sources/JournalData/REPORT.md) | Bulk downloads, credits, duplicates, source checksums |
| [03_Annotations](03_Annotations/) | [Photo traces](03_Annotations/Photos/REPORT.md), [box review](03_Annotations/Boxes/REPORT.md), [Rifat traces](03_Annotations/Rifat/REPORT.md), [journal panels](03_Annotations/JournalFigures/REPORT.md) |
| 04_Models (local) | Previous model plus four experiments, settings, weights and logs. All 95 IDs and exclusions (local) |
| 05_Benchmark (local) | Scores, paired comparisons, per-photo results, predictions and verification |
| [06_Code](06_Code/README.md) | Training, inference, review tools and rerun instructions |
| 07_Previews (local) | Check primary (local), challenge (local) and external (local) predictions. Cyan is the reference and pink is the prediction on these comparison sheets. |

Keep the original RicePilot folder and Downloads archives intact. The numbered folders contain this study. Earlier optics, choy sum and rice pilot work stays in place. The source archive paths and local training environment are documented in the code guide.
