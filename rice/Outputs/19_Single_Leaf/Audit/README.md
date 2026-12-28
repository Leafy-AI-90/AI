# Training photos and review coverage

**Several visible blades were common in the training material.** This includes the selected A model, which used no whole-photo healthy negatives. A later experiment introduced healthy negatives. Only ten of those 218 healthy photos showed one isolated blade. No user decision for any of those 218 appears in the saved lesion-review ledgers.

## Framing

All 477 photos by ID and model (local) · Historical gallery roster (local) · Cross-check (local)

| Fit roster or subset | Photos | Single | Dominant plus vegetation | Multiple | Uncertain |
|---|---:|---:|---:|---:|---:|
| Original expanded B0 | 164 | 82 | 51 | 17 | 14 |
| A512 and 256 context, each | 240 | 95 | 107 | 23 | 15 |
| B and encoder continuation, each | 477 | 109 | 139 | 214 | 15 |
| M fit only | 439 | 107 | 135 | 182 | 15 |
| Healthy subset of B | 218 | 10 | 17 | 191 | 0 |
| Healthy subset of M | 182 | 8 | 13 | 161 | 0 |

These are estimates from AI visual inspection of the [roster previews](historical.py), counting photo IDs before in-memory augmentation. Single means one visible blade or section, including close crops. Dominant means one principal blade with visible background vegetation or another green fragment. Multiple means at least two prominent blades or a group without a clearly isolated subject. Uncertain includes tight crops, occlusions and blur. Each photo gets one category. Counts do not establish independent plants or multiple symptomatic blades. Some RiceSeg entries show transformations of the same subject. Tables overlap and must not be summed.

The 186 RiceLeafBD photos comprised 10 singles and 176 multiple-blade arrangements on paper. The 32 AACS field photos comprised 17 dominant views and 15 multiple views. Field sheet (local) · RiceLeafBD sheets 1 (local) · 2 (local) · 3 (local) · 4 (local) · 5 (local) · 6 (local). Numbers in these sheets are zero-based gallery roster positions.

## What was vetted

- Original training (local) used a frozen ImageNet MiT-B0 and a new decoder. No earlier MobileNet weights were transferred. Initial fitting used 47 blast and 93 competing brown-spot records. The expanded run added 24 PlantSeg blast masks. The 164 inherited images have no user decisions in the two later annotation ledgers. Existing source masks and technical checks supplied supervision.
- [A and context](../../09_Reviewed/README.md) started from the expanded checkpoint. They used those 164 plus 76 partial annotations, consisting of 69 direct approvals, four accepted originals with requested additions, and three approvals interpreted from notes and later confirmed. [The second review](../../10_Round2/Audit/README.md) covered 23 revisions and three confirmations. The later 95 partials included the additions and 19 newly included photos. These decisions concerned marked regions. They did not approve all photos, their framing or whole-frame diagnoses.
- [E](../../12_Augmentation/Healthy/README.md) and hard-negative runs added 132 RiceLeafBD negatives. [Encoder comparisons](../../14_Encoder/Healthy/README.md) added 54 more and the continuation added 32 AACS photos. The source labels and AI thumbnail checks served as negative supervision. The saved user approval process covered the partial masks only. B used all 218 negatives. [M](../../17_Multiscale/Audit/README.md) withheld 36 healthy and two PlantSeg photos from its own fit. Earlier models had seen them. These experiments did not replace selected A.

## Zenodo

Corresponding training IDs and decisions (local) · Full-frame evidence (local) · Transformed example (local)

The IoT-RiceMobileNet archive overlaps earlier nonhealthy material. Similar content does not establish which archive supplied a photograph. The training manifests point to earlier project sources. None of the 218 healthy negatives came from this Zenodo archive. A different Zenodo collection, Makeni, supplied [23 external evaluation photos](../../12_Augmentation/Healthy/README.md).

- B and M have 39 full-frame matches above 0.99 grayscale correlation under rotations and reflections. Two additional RiceSeg variants, BROWNSPOT2_071 and BROWNSPOT2_170, align over the lower region with brown_spot(173). Their green corner may be a transformation artifact. They are counted separately as partial matches. Across the 41 project IDs, 20 show one blade, 20 have a dominant blade plus other green material and one shows multiple prominent blades, BROWNSPOT6_011.
- Of those 41, 33 RiceSeg IDs have no decision in the partial-mask registers. BD0402, BD0421, BD0613, BD0673 and BD0939 have first-round acceptance. Hasan0176 has a text approval later confirmed. Hasan0177 and Hasan0181 entered with revised approval. A used the first six of these eight reviewed photos plus the 33 RiceSeg photos, giving 39 overlapping training IDs. The eight overlapping IDs from the 48-photo benchmark have no entry in either partial-mask approval set.

## New single-blade review

13 pending (local) · All 14 checks (local) · [Source and selection](../NewSources/README.md) · Closest previous photos (local) · Visual comparisons 1 (local) · 2 (local) · 3 (local)

All 14 Do candidates were screened against 12,159 prior file hashes, 2,564 RGB hashes and 6,616 image descriptors, including all 575 previous review candidates. The 22 sealed records were checked only by metadata. The 362 additional local candidates (local) yielded no suitable close-up. The Do originals shared a silhouette with Rifat. A second comparison covered all 1,299 Rifat photos including 420 healthy screen images. No identical file, matching Rifat stem, available capture-time match or visually convincing duplicate emerged. The largest normalized Rifat texture correlation was 0.538 rounded up. Most Rifat files lacked capture times. Do and Riyaz archive indexes showed no conflicting class or validation membership by size and CRC for these 14. N0003 was withheld for focus. Resized thumbnails and eight square orientations cannot exclude arbitrary crops or repeated views of one plant. This is a style review only. No training or user approvals occurred here.
