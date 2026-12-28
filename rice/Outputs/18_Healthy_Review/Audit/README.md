# Photo inventory audit

**402 unreviewed photographs are in the human review inventory (local).** All source labels remain provisional. No model prediction, training, label acceptance, split assignment or negative mask creation took place in this audit. Source JPEGs are unchanged. Each manifest path resolves from the 18_Healthy_Review folder. IDs are stable across folders, and gaps are intentional.

| Source and credit | Staged | Pending | Basis and limitations |
|---|---:|---:|---|
| [Paddy Doctor, Petchiammal et al.](../Field/README.md) | 196 | 193 | Project AgML train release, normal class. Field scenes include multiple plants. |
| [Rimi and Chowdhury](../Journals/README.md) | 80 | 80 | RiceLeafBD v1. Different DOI from the prior Islam dataset. |
| [Munna et al.](../Journals/README.md) | 40 | 40 | RiceLeafDiseaseBD v3. Earlier blast examples came from this collection. |
| Azis, Fadlil and Sutikno (local) | 61 | 61 | Expert-labelled normal class. The published record distinguishes labelled and unlabelled pools and specifies no train/test partition. |
| [Vallejos Rodríguez](../Archives/README.md) | 28 | 28 | Copallín healthy train JPEGs. All 28 released and pre-processing hashes were unique across source split records. |
| [Hasan et al.](../Journals/README.md) | 70 | 0 | Prior project and upstream split overlap. |
| [IoT-RiceMobileNet](../Archives/README.md) | 100 | 0 | Overlap with Paddy Doctor and unresolved origin. |

The five pending collections report **CC BY 4.0**. Source links and labels (local) accompany the [journal credits](../Journals/README.md), field DOI metadata (local) and [archive rights records](../Archives/README.md). The citations describe publisher claims. The audit checked source evidence and supplied file digests, without establishing ownership or verifying that every scene is unique or symptom-free.

## Reasons for exclusion

- **Hasan.** Matching original JPEG bytes to the pinned AACS tree (local) identified 45 upstream train, 13 validation and 11 test files. JH050 was unresolved. Fourteen of the 45 train aliases entered round 15 training, with 11 in round 17 fit and three in development. The other 31 are earlier held or alternate views. Per-ID evidence (local) distinguishes our project from the upstream partitions. Three reserved rows outside the first duplicate and burst checks are indexed for viewing only (local). All 70 stay outside the main queue.
- **IoT.** Comparison against all 1,764 normal Paddy Doctor train photos (local) identified 48 strong visual matches despite different bytes. Their documented Paddy counterparts took precedence. The other 52 IoT records have uncertain provenance. All-class checks (local) also flag possible related scenes for A0058 and A0064. These similarities cannot establish a diagnosis.
- **Paddy Doctor.** F0131 and F0132 grouped with F0116 and F0091 respectively. F0135 scored 0.9145 against AACS013. The conservative filter can reject visually similar but distinct scenes. No excluded photo was deemed unhealthy by this audit.

## Controls and remaining risks

Checks for all 575 files (local) record source SHA-256 verification, decoded upright RGB digest, dimensions, orientation, nearest comparisons and decision reasons. Candidate links (local) include hash, visual and close-session relationships. All 402 pending rows have unique byte and decoded RGB hashes. No pending RGB digest matched the older JournalData index. Width and height refer to upright images. Sixteen pending JPEGs have EXIF 6. Sixty-three report nonstandard EXIF 0 and display as stored.

Protected pools (local) overlap. Their union spans **11,240 exact file hashes**, including all 22 sealed cases checked only through metadata. [Reference construction](reference.py) combined the earlier [10,555-hash ledger](../../12_Augmentation/Healthy/Code/check.py) with later training, evaluation, quarantine and duplicate groups. No pending record matched that protected union. The 5,679 available reference thumbnails support additional checks. Metadata-only photos cannot undergo visual comparison.

[Screening](merge.py) used mean-centered grayscale correlation at 24 × 24 under eight rotations and reflections, plus a 63-bit DCT hash under the same transformations. Correlation ≥0.90 or at most five bit differences linked similar photos. Among pending images, the maximum prior correlation was 0.8802. Thirteen had scores above 0.85 and carry caution notes. No transform was exported as an additional photo.

Timing checks (local) flag 10 pairs involving 17 pending IDs taken within eight seconds on the same camera model. Time proximity alone cannot establish repeated leaves. Related plants, irregular crops and undocumented publisher transformations may remain. No independent field-test claim follows from the inventory.

## Reproduction

With the local project Python environment, run [reference.py](reference.py), [merge.py](merge.py) with `--final`, then [postcheck.py](postcheck.py) in a copy of the completed folder structure. The merge calls [upstream.py](upstream.py). Source-level completion files, earlier local indexes and the existing handoff archive are required. The final manifest SHA-256 is `175620e7ed2ab31e853279aec6e286897424efbc749be9a137aea5c543dfafe2`.
