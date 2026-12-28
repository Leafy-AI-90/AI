# Multi-leaf experiment inputs

All 26 healthy photographs, split by use (local) · 17 blast controls (local) · Frozen 43-image manifest (local) · Full register (local) · Exclusions (local)

The user authorized a separate multi-leaf experiment. This is collection-level permission. It records no individual approval. The archive provides image-level labels. They cannot rule out small lesions in healthy-labeled frames or identify the location or pathogen of marks in blast-labeled frames. No masks were supplied to the experiment from this archive.

| Role | Archive label | Photos | Visual groups | Image use |
|---|---|---:|---:|---|
| train | healthy | 15 | 12 | Healthy-only adaptation pool |
| eval_healthy | healthy | 11 | 7 | Held out from adaptation |
| eval_blast | leaf_blast | 17 | 6 | Held out from adaptation |

All 43 are full 480 × 640 JPEGs. Each local photo is byte-identical to its archive member. Z034 corresponds to healthy(34).jpg, B000 to leaf_blast(0).jpg, and so on. The manifest (local) retains full paths, local filenames, labels, groups, SHA-256 and decoded RGB hashes. Its SHA-256 is `3c1f29b95d6e15ae346b40531860ae1eeed770ca08231b81e7d5e4e29af4c34a`. Only the train rows are eligible as new fit inputs. The holdout images remain in the Data folder so that evaluations can reuse the exact split.

## Grouping and limitations

The ZIP carries no reliable capture identifiers or times for these images. Filename proximity, common appearance, background features and whole-frame similarity were used to group likely relatives before evaluation. Healthy training IDs stop at Z085. The V groups are drawn entirely from the visually different Z087–Z109 block, which has greener, more upright stands and different lighting. The two blocks can differ systematically. These are held-out visual groups from a shared release. Plant, site and publisher independence are unknown.

All 17 blast controls show multiple leaves or a stand. B004, B010, B011, B013 and B015 also show a prominent focal blade. B003 is a wider stand. Glare, shadows, dry foliage and occlusion occur. The conservative P-sun group contains ten highly sunlit frames. Treating these as ten fully independent replicates could substantially overstate precision. This is a small image-level alert check. It does not measure lesion localization, pathology or external generalization.

The existing 95-row Leafy_review_decisions.csv and 26-row Leafy_review_round2.csv were checked in Downloads. Neither contains selected IDs. They concern earlier annotations, including project images corresponding to other, excluded Zenodo blast files. No matching Healthy_review_175620e7ed, Historical_framing or Single_leaf_style JSON/CSV export was located in the project or Downloads. Unexported browser choices are not available here. The earlier rejection of all 402 round-18 images was honored as a batch. No round-19 single-leaf candidates were added.

## Accounting for every eligible source folder

Each row has one primary disposition in registry.csv (local). The member path and duplicate_of column preserve additional evidence.

| Healthy disposition | Count |
|---|---:|
| Selected for training | 15 |
| Held out | 11 |
| Near-copies of 48 rejected round-18 photographs | 54 |
| Possible related frame Z032, compared with F0154 | 1 |
| Ambiguous label or possible diseased scene, Z063, Z069, Z092 | 3 |
| Additional byte repeats Z079, Z080 and Z082 of Z078 | 3 |
| Strong internal similarity Z064, Z067 and Z103 | 3 |
| Other repetitive views within a scene or framing group | 17 |
| Uncertain framing or detail Z068, Z091 and Z099 | 3 |
| **Total healthy** | **110** |

The 54 rejected-file near-copies represent 49 distinct archive file hashes, including Z053. Five of the ZIP's eight duplicate healthy entries are included there. The three remaining repeats are accounted for separately above. The 54 matched the previously rejected Paddy Doctor gallery views. The entire IoT archive was held out of that gallery. Earlier [Paddy Doctor cross-checks](../../18_Healthy_Review/Field/README.md) raised additional concerns about two shifted hispa scenes, Z063 and Z069. Their exclusion does not relabel them.

| Leaf blast disposition | Count |
|---|---:|
| Held out as multi-leaf controls | 17 |
| Verified historical image overlap, 15 fit, 2 development, 3 paired evaluation entries | 20 |
| Other broader prior-source similarity flags | 58 |
| Further close-up or high-overlap archive block holds | 27 |
| Additional visually repetitive, ambiguous or low-visibility views | 11 |
| **Total leaf blast** | **133** |

The [previous exposure audit](../../19_Single_Leaf/Exposure/README.md) ties the 20 confirmed entries to project files and their actual roles. The 58 other flags use a conservative 0.90 comparison trigger on a broader source inventory. They do not establish that those images were used in a fitted model. The remaining 27 and 11 are precautionary exclusions. Only entries from B000–B027 were considered for the multi-leaf challenge. Other ZIP classes (530 files) supplied no training or evaluation rows.

## Verification

- [Source](https://doi.org/10.5281/zenodo.21140529) — eimran, IoT-RiceMobileNet v1.0.0, 2 July 2026. The Zenodo record (local) states [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The archived README leaves terms pending. Cross-collection overlap prevents a claim of independent capture or ownership. See the [record and integrity review](../../19_Single_Leaf/Zenodo21140529/README.md). Contact sheets resize and label previews. The JPEGs are unchanged.
- The verified local ZIP (local) has SHA-256 `a98b01408f6162d1b49d6d372561c9586536a97e849aede33c7675cfbec90fb2`. Only archive photos were read. No ZIP code ran.
- Cross-checks (local) compare all 243 healthy and leaf blast entries against the 11,240-hash prior ledger (local), 5,679 available protected descriptors, the rejected 402, and the 13 newer single-leaf images. No selected hash matched. No sealed test image was opened. Metadata-only checks cannot exclude transformed copies of unavailable scenes.
- The selected views versus the closest gallery frames (local) were manually inspected. Eight right-angle/reflection alignments used normalized 24 × 24 grayscale frames. The largest retained correlation was 0.8201 to a gallery frame and 0.8641 to a broader protected reference. A ±2-pixel translation check on the central 20 × 20 of these thumbnails reached 0.8254 or less against the galleries. The minimum 63-bit perceptual hash distance across prior descriptors and the two galleries was 10.
- The 40 × 40 project image audit (local) covered every recorded training/development source and both evaluation pools, including five overlapping windows. Across retained frames the largest complete-frame match was 0.7093 or less to the project development/training set and 0.7398 or less to the 48/894 evaluation photos. Window similarity stayed below 0.796. Cross-split similarity among the new groups stayed below 0.745. File hashes, decoded hashes and group IDs are disjoint. Comparison against the other ZIP classes found no high-scoring alternate-label recodes. Similarity screening cannot guarantee independence or identify all transformed copies.
- [Preparation code](prepare.py) regenerates the audit and manifest from checked local inputs in a separate reproduction folder. Remaining healthy candidates (local), blast inventory (local) and closer blast screening (local) are inspection evidence. The manifest governs actual experiment membership.
