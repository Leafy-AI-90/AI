# Independent boundary audit

**Retain A_filtered.** The release decision (local) follows the [fixed protocol](../Benchmark/protocol.md). B_joint retained the same 452 of 474 blast alerts and 115 of 420 healthy alerts. It improved contour F1 within tolerance and reduced fragmentation, but lost previous matches and joined two separate reference lesions. None of the 19 configurations passed the release or segmentation-only criteria.

## Boundary and fragmentation results

Metrics use the 30 blast mask pairs. A split counts a marked lesion touched by multiple predictions. A merge counts a prediction touching multiple marked lesions. Unmatched predictions fail one-to-one IoU matching at 0.50. These counts can overlap.

| Measure | A_filtered 128 | B_joint 128 | A_filtered 512 | B_joint 512 |
|---|---:|---:|---:|---:|
| Pooled mask IoU | 30.787% | 30.913% | 31.617% | 31.648% |
| Contour F1 within tolerance | 52.305% | 52.893% | 45.713% | 45.947% |
| Exact contour F1 | 25.730% | 25.955% | 7.751% | 7.580% |
| Split targets | 19 | 17 | 17 | 14 |
| Merged predictions | 6 | 7 | 8 | 9 |
| Unmatched predictions | 117 | 109 | 136 | 125 |
| Enclosed holes | 4 | 0 | 5 | 7 |

Native contour F1 rose within four pixels but fell for exact agreement. Three native splits resolved without new ones. Both grids newly merged RB13 regions 6 and 7. At 512, B_joint removed 738 marked pixels and added 911. Every previously touched target still had overlap, even where IoU matching failed. Per-image changes (local) · Merge pairs (local)

## Identities and partial results

- **B_joint** kept 27 small matches at 128 by losing three and adding three. At 512 the count fell from 23 to 20. It lost PS77 #9, PS78 #4, RB13 #3 and RB13 #7, and gained PS79 #12. RB13 #3 was one of two previous tiny matches. All 40 larger native matches survived and two were gained. Total native matches fell from 63 to 62.
- **A_recover** kept the same photo flags. At 128 it kept all prior matches, added three small ones and reduced unmatched regions from 117 to 115. At 512 it exchanged PS78 #4 for PS79 #12 and increased holes from 5 to 19.
- **B_filtered** reduced healthy alerts to 104 by removing eleven, but also removed four blast alerts, leaving 448. At 128 it lost three small matches and gained five. At 512 it lost two small and one larger match while gaining three small and four larger ones. **B_raw** kept all previous native matches and added one small hit, but produced 1,010 unmatched native predictions and lost four prior blast alerts while adding three.

Individual photo changes (local) · Changed lesion IDs (local) · All configurations (local)

## Verification and limits

- Verified the roster and file hashes against the earlier source audit. All 477 training hashes are distinct from development, mask evaluation, screen, quarantine, sealed metadata and independent healthy files. The training and calibration code uses training and development records only. Exact hashes cannot establish plant independence.
- Six epochs comprised 2,862 exposures, 198 steps and 1,308 healthy mining records. The encoder stayed fixed and all 23 decoder tensors changed each epoch. Recomputed supervision bands and development scores. Epoch 5 (local) won after 165 steps. Training took 160.6 seconds through selection. The development score benefited from fewer excess fragments despite slightly worse contour F1. Its two-pixel square tolerance differs from benchmark Euclidean tolerances.
- The original training pigment check used unrotated RGB for EXIF-oriented AACS095. Replaying that photo in the teacher orientation removed its veto. The aligned replay (local) gives **11 of 45** healthy training alerts vetoed, correcting 12 of 45 in the frozen record. The evaluation rules remained frozen. The veto did not change screen alerts.
- [Independent checker](audit15.py) verified the 1,824 saved masks against source annotations at both grids. It used minimum filters for inner edges and Euclidean disk filters of radius 1 and 4 for pooled boundary matching. It checked all small, tiny and larger identities, reconstructed raw flags from projected scores and verified screen flags against recorded eight-connected component sizes. All 437 external records (local) had zero alerts. The 23 external healthy representatives and the main evaluation sets are reused. Source labels do not establish disease status.

