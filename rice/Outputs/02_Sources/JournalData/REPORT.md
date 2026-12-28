# Journal-linked rice leaf photographs

25 December 2026 | Local acquisition and visual triage

**First review pool** - 673 Blast and 595 Healthy images from one journal-linked dataset after exact deduplication and exclusion of a contradictory label. These are image-level categories. No new independent dense-mask cohort was established. No training or inference.

| Source | Downloaded subset | Disposition |
|---|---:|---|
| Rifat et al., [Mendeley Data v1](https://data.mendeley.com/datasets/vwv3nry3wr/1) linked by [Hasan et al., Data in Brief](https://doi.org/10.1016/j.dib.2025.111977) | 696 Rice Blast and 603 Healthy JPEGs | 674 and 596 distinct hashes within folders. One shared hash. Exclude both RB_361.jpg and HL_56.jpg. |
| Islam et al., [RiceLeafBD v1](https://data.mendeley.com/datasets/sjkptpgv79/1) | 720 distinct Blast JPEGs | Hold. The record says 339 Blast and 2,545 total. Archive has 720 Blast and 3,150 class-folder JPEGs. All 720 names indicate 2024-11-03. 300 x 300, repeated arrangements likely. Journal publication unverified. |
| [Sethy v1](https://data.mendeley.com/datasets/fwcj7stb8r/1), [Computers and Electronics in Agriculture](https://doi.org/10.1016/j.compag.2020.105527) + [Zinsou and Houndji, RiceSeg v1](https://data.mendeley.com/datasets/92jc6w6mcy/1) | 1,440 Blast photos and 1,440 raw masks | Already indexed. 960 unique photo hashes, 90 shipped previously and 870 additional hashes restored locally. 79 similarity groups, 80 filename families. Preserve existing split and review exclusions. |

## Files and verification

- Source ledger (local) lists authors, DOI where verified, terms, paths, counts and acquisition status. Counts describe selected extracted files. Do not add archive members, thumbnails or paper figures. No boxes or papers downloaded. The three complete archives total 222,025,613 bytes. Each matched its Mendeley SHA-256 and length in the adjacent JSON. Only Blast was extracted from those archives.
- Rifat source archive [Rice Dataset.zip](https://data.mendeley.com/public-files/datasets/vwv3nry3wr/files/870d94bc-4acb-4526-92a7-21a6f855b461/file_downloaded) is 2,328,978,900 bytes. Used HTTP 206 ranges for the last 4,000,000 bytes (saved as Rifat_index.bin), original Blast bytes 2108702904-2221190202 and Healthy bytes 1911478315-2019397327 inclusive. Verified range lengths and each extracted member CRC. No full-archive digest claim. Augmentation folders excluded. Total data transfer for these four sources was about 446 MB.
- Image manifest (local) records sizes, paths, file hashes and decoded RGB hashes for 2,019 new-source files. All decoded successfully. 1,989 unique file hashes and 1,989 unique RGB hashes. No byte matches to the 5,932 primary index rows, 98 external entries or supplied preview and original hash lists in Files.zip. Original preview-source hashes rely on supplied manifests. Exact differences cannot establish unique leaves, absence of crops or independent test groups. Duplicate decisions (local) take precedence over first-seen flags in images.csv.
- Indexed pairs (local) maps Sethy photos to unmodified RiceSeg JPEGs. All 1,440 photo hashes matched the old index, all masks matched dimensions and had foreground and background at grayscale >=128. Keep 1,152 source train and 288 source validation assignments. The original screening decisions and replacement polygons still apply. Mask agreement with visible marks needs review.

## Visual triage

Inspected 20 evenly spaced thumbnails per subset. Blast (local) and Healthy (local) frequently show isolated leaves on white, variable contrast and hard shadows. "Original Dataset" is the publisher's directory designation. It does not certify camera originals. RiceLeafBD (local) often shows several cut or overlapping leaves on light backgrounds. Neither collection establishes performance in cluttered fields.

Start with annotation candidates (local). Rifat0294 has elongated reddish marks, Rifat0111 combines marks with shadow and Rifat0257 is underexposed. Verify every mark at native size, including ambiguous edges and other symptom types. Independently inspect healthy candidates before assigning empty masks. All candidates remain unapproved. Group related views, rotations, crops, bursts and shared scenes before any split. Keep ambiguous relationships out of independent testing. No pathogen confirmation or physical size follows from RGB labels.

## Remaining sources and attribution

[BanglaRiceLeaf, Data in Brief](https://doi.org/10.1016/j.dib.2026.113050) reports 1,086 Leaf Blast images. [Harvard Dataverse](https://doi.org/10.7910/DVN/XAOBYW) access returned 403 via the service status page. No files acquired. [Cao et al.](https://github.com/qingyun259/RiceLeafBlastDataset) specify academic use only. Existing RBNet, PlantSeg and Bangladesh box collections were excluded from fresh counts.

All acquired datasets list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain ledger credits, links, license and modification history. Original selected bytes were preserved. The contact sheets resize, arrange and caption photographs for review. No prior work was edited.
