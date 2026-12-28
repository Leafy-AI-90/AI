# Healthy rice photographs for E

The only additional training inputs are the **132** rows in train.csv (local). The independent Sierra Leone collection is reserved in full for external evaluation. All manifest photo paths start at Outputs. Whole-photo labels are weak supervision. No plant IDs, pixel-level lesion masks, or pathogen tests were supplied with these healthy photographs.

## Training selection

Selected photos 1–66 (local) · 67–132 (local) · Shortlist decisions (local) · All candidate checks (local)

[Islam, Habib, Hasan and Mojumdar, RiceLeafBD v1](https://data.mendeley.com/datasets/sjkptpgv79/1) describe field collection around Dhaka in October–November 2024. The deposited photographs show cut, often overlapping blades laid on light sheets. These views vary in their arrangement, colour, focus, shadows and lighting. Their common setup limits transfer to plants in a field.

The source record says 923 Normal Leaf photographs among 2,545 items. The local archive (local) matched its published file metadata (local), including 21,642,468 bytes and SHA-256 ea5da4b300af32998d4d2c396f5033b3d82843f5e9629a15bfc1131f744c9d2b. It has 834 Normal_Leaf JPEGs among 3,150 class-folder JPEGs. This discrepancy remains unresolved. We used the folder label as a provisional negative and kept the original 300 × 300 files unchanged. The archive contains no separate augmentation directory. Neither camera originality nor absence of undisclosed edits is certified.

| Stage | Photos retained | Evidence |
|---|---:|---|
| Normal_Leaf folder decoded | 834 | All exact file hashes distinct |
| Filtered for prior similarity and visible green | 785 | Removed 48 with nearest prior correlation at least 0.90 and one outside the green coverage bounds |
| Diverse shortlist | 189 | One per similarity component at most, at least 10 seconds between filename times, pairwise correlation below 0.85 |
| AI visual review | 133 | Withheld 27 for flecks or damage, 15 for uneven exposure, 7 for distractions, 4 for possible blur and 3 for seed heads |
| Frozen training list | 132 | One additional image left unused to match the training allocation |

All 189 shortlisted images were inspected in sheet 1 (local), sheet 2 (local), sheet 3 (local) and sheet 4 (local). These decisions are thumbnail triage, not user-reviewed lesion annotations. The frozen 132 contain 97 views dated 31 October and 35 dated 3 November by filename. No independent holdout was formed from the remaining 702 because repeated leaves, bursts and shared collection conditions would make the estimate misleading.

## Leakage audit

Compared each file against 10,555 distinct SHA-256 values from the project, including the 5,932-row primary index, all 98 external entries, original and compact preview hashes, historical training rows, and all local JournalData entries. No matches. All 22 sealed-test entries were checked by metadata only. The Rifat collection, including its 894-photo screen, contributes zero new training images.

The image comparison used 4,994 accessible, distinct reference photos. The score is the largest centred grayscale correlation at 24 × 24 over the eight square rotations and reflections. Within the candidate set, connected components at 0.90 linked similar views. The largest score between training selections was 0.81384 rounded up. Against existing references the maximum was 0.89824 rounded to five decimals. Pair 1 (local), pair 2 (local) and pair 3 (local) put 125 selections beside their closest prior photos in JournalData. The other seven closest matches were inside project archives and were also screened numerically. Similar layouts on white often correlate despite visibly different leaves.

The image check cannot establish plant independence, detect every crop or rule out near matches to files available only through metadata. Distinct views can contain the same physical leaf. No model score, benchmark IDs or predictions informed healthy selection.

## External evaluation

23 frozen representatives (local) · Contact sheet (local) · [Protocol](Validation_protocol.md) · All 86 unique files by group (local) · Archive inventory (local)

[University of Makeni, Zenodo v1](https://zenodo.org/records/17175416), copyright 2025 UNIMAK, supplied the independent source. Its PLANTHEAD collection in Sierra Leone includes a healthy rice ZIP and three other disease-labelled archives. Only the healthy ZIP was downloaded. Repository metadata (local) identifies the rice species as Oryza sativa and the licence as CC BY 4.0. The 362,135,205-byte ZIP matched MD5 2941309b28a8d3780b0efe95e3a30081. All 89 JPEG member CRCs passed.

Inspected all 89 in sheet 1 (local), sheet 2 (local), sheet 3 (local) and sheet 4 (local). They show leaf blades, mostly laid on textured surfaces. ORYSA_33 has a small dark mark, ORYSA_18 a lighter patch and ORYSA_50 a pale dot. The archive label does not establish that every pixel is disease-free. Kept the source labels unchanged and retained ambiguous views under the predeclared criteria. No clearly unrelated subjects were seen.

- Three byte repeats were removed. ORYSA_56 repeated ORYSA_51, ORYSA_8 repeated ORYSA_30, and ORYSAa_78 repeated ORYSA_1.
- All 86 remaining files had distinct capture times from Canon EOS M50m2 metadata on 2, 5 and 9 March 2022. No exact project hash matches were found. No separate augmentation folders were present. This is consistent with repeated camera captures. It does not rule out undisclosed derivatives.
- There were 91 pairs linked by original times at most 15 seconds apart and 17 pairs linked by at least 0.90 image correlation. These links can overlap and produced 24 connected components. One six-image white-background component exceeded the prior-source similarity screen and was excluded in full. A shared layout can trigger this conservative exclusion without being a copied file.
- The lowest SHA-256 in each remaining component selected 23 photographs, 17 on 2 March and six on 5 March. No model score was used. This is a small comparison drawn from two camera dates. Even different groups may share a plant or setting. The screen estimates disagreement with image labels only.
- Thumbnails honour EXIF orientation. The benchmark agent retained the same raw JPEG orientation and decoder as the older screen for both models.

## Credits and reproducibility

Source ledger (local) gives attribution, rights, file status and transformations. The two photo sources and the Rifat comparison thumbnails are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Preserve credits, attribution links, licence and modification notes when sharing. Originals were preserved without changes. [Rimi and Chowdhury](https://data.mendeley.com/datasets/kx9rx8p2mz/1) and [Raki et al.](https://data.mendeley.com/datasets/jw7hp6r5gj/1) supplied metadata, but file requests returned HTTP 403. No photos from either are included.

The training manifest SHA-256 is 74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064. The evaluation manifest SHA-256 is 48c35a768093329e90122329543c0f3a7076d34bab6cf2f973fb96c1335f56e3.

[Scripts](Code/) use Healthy as the working directory and the project Python environment with NumPy, SciPy and Pillow. Training selection used check.py, select_pool.py and publish.py. The nearest-pair display used visual_pairs.py. Validation used zenodo_get.py, validate.py and freeze.py. The archived ZIP directory is retained alongside the complete ZIP to reproduce the streamed extraction. Manifests are frozen. Run reproductions on copies.
