# Retrospective framing review

Healthy-labelled photos only (local) · All 477 historical photos (local) · Per-photo ledger (local) · Model rosters (local)

These 477 distinct photos were in the historical Round 15 B fit set. The gallery uses uncropped EXIF-aligned previews from original files verified against the training SHA-256 records. This is a separate queue from the new style review (local). It excludes the 48 evaluation pairs and 894 screening photos.

Each decision starts Pending. Classify framing, select **Retain**, **Exclude** or **Hold** and add notes. Use **Export JSON → Download JSON** to save `Historical_framing_98a333bc65.json`. Filters only change the displayed subset. The export covers all 477. Decisions concern future use and do not alter previous training, evaluations or annotations.

## Framing and archive overlap

The independent visual count (local) found 191 of the 218 historical healthy-labelled photos showed multiple blades. Another 17 had one dominant blade with vegetation behind it, and 10 showed a single isolated blade. Use the Auditor framing filter to inspect these groups. Your decisions start Pending regardless of these classifications.

Review visual counterparts (local) · Historical IDs (local) · Image pairs (local) · Additional pairs (local) · Corner differences (local)

Zenodo 21140529 has close visual counterparts of **39 historical training IDs** and **two additional partial variants**. The latter both resemble brown_spot(173).jpg with corner differences. The 41 affected IDs comprise 23 brown spot masks, 10 blast masks and eight approved partial annotations. None of the 218 healthy inputs is among them. The Round 9 A512 fit included 37 of the 39 plus both variants. The later B and M fits included all 41. These counts refer to project photo IDs. They do not establish distinct scenes or direct ingestion of the Zenodo ZIP. Matched fit rows (local) · Per-run exposure checks (local) · [Visual composition report](../Audit/README.md)

## What had been vetted

The earlier reviews covered partial lesion annotations in Round 1 (local) and Round 2 (local). All 76 first-round images carried over. Of these, 69 retained the first-round annotation status and seven had follow-up decisions. Nineteen additional photos brought the total to 95. Those reviews addressed lesion regions. No separate approval of overall framing is inferred.

The remaining photos are 71 blast and 93 brown spot images with existing masks, plus 218 healthy-labelled photos. The earlier annotation records do not document individual framing decisions for these 382 images.

## Selected training runs

Membership means direct inclusion in each specific fit roster, without attributing inherited weights or counting augmentations. The model filter uses exactly these records. Other seed runs and experimental variants are outside this ledger.

| Model | Historical run | Fit photos | Healthy-labelled |
|---|---|---:|---:|
| A512 | Round 9 reviewed model (local) | 240 | 0 |
| C256 | Round 9 context model (local) | 240 | 0 |
| R10 | Round 10 continuation (local) | 259 | 0 |
| E | Round 12 healthy augmentation (local) | 391 | 132 |
| HN | Round 13 hard negatives (local) | 391 | 132 |
| FT | Round 14 encoder (local) | 445 | 186 |
| FTplus | Round 14 continuation (local) | 477 | 218 |
| B | Round 15 boundary model (local) | 477 | 218 |
| M | Round 17 multiscale (local) | 439 | 182 |

Round 17 assigned 38 earlier fit images to development, comprising 36 healthy-labelled images and two blast images. Another 30 legacy development photos remained outside this gallery. See the Round 17 split (local).

The unmodified [Zenodo archive inspection](../Zenodo21140529/README.md) is separate from this historical gallery. The roster identifies the actual files used. Similar or re-encoded copies can appear across datasets.

