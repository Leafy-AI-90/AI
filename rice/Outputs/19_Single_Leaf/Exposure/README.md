# Zenodo image overlap with the actual training runs

**No training input was attributed to the [IoT-RiceMobileNet release](https://zenodo.org/records/21140529). However, 39 training IDs used by the default A model show disease photographs also present in that archive.** The corresponding project files came from the RiceSeg handoff and the Boxes and Photos collections. None of the 110 Zenodo healthy entries matched. No file or full decoded RGB hash was shared across the two sides.

The audit used the existing ZIP as image evidence only. No archived code or weights ran, no model was trained, and no earlier review or training file changed.

## What the counts mean

| Actual role | Project IDs | Full-frame matches | Additional partial variants | Matched IDs | Matching ZIP entries |
|---|---:|---:|---:|---:|---:|
| Default A, each of 512 and 256 | 240 | 37 | 2 | 39 | 29 |
| Round 10 and round 12 without healthy additions | 259 | 39 | 2 | 41 | 31 |
| Round 12 E and round 13 | 391 | 39 | 2 | 41 | 31 |
| Round 14 primary | 445 | 39 | 2 | 41 | 31 |
| Round 14 continuation and round 15 B | 477 | 39 | 2 | 41 | 31 |
| Round 17 M fit | 439 | 39 | 2 | 41 | 31 |
| Round 17 development | 68 | 5 | 0 | 5 | 4 |
| Paired evaluation | 48 | 8 | 0 | 8 | 11 |
| Photo screening | 894 | 0 | 0 | 0 | 0 |

The same IDs recur across runs. Rotations, related variants and duplicated entries occur on both sides. Counts of matched IDs, ZIP members and unique physical leaves are different measures. The two A resolutions shared the same 240 originals. The round 12 A lock (local) points to round 9 (local), with zero updates. [Round 17 selected A_filtered](../../17_Multiscale/selected.json). Combined uses A and the round 15 boundary model B (local). The later B training set contains all of A's IDs. The B in the round 12 augmentation experiment was a separate run.

- **Default A.** Of the 39 training IDs, 23 are RiceSeg brown spot competitors and 16 are blast positives. The positives comprise ten RiceSeg images, five Boxes images and one Photos image. The matching archive entries are 16 brown spot and 13 blast. There were no healthy-labeled originals in A. Some disease photos include other blades in the background or show several foreground leaves, as in brown_spot(22).
- **B and M.** Both include the same 39 matched IDs and two further Photos blast positives. Their healthy inputs came from Islam and AACS. B used 186 and 32 respectively. M fit used 156 and 26. None matched any Zenodo class. M fit exposure counts are distinct from prior training of the frozen components.
- **Other classes.** No content matches for the ZIP’s healthy, bacterial leaf blight, leaf scald or narrow brown spot folders. The 60 matching file pairs had consistent source classes. A project mask’s treatment of a brown spot as a competing non-blast mark does not turn that photograph into a healthy example.
- **Evaluation.** Five RiceSeg brown spot IDs and three blast IDs in the paired 48 correspond to eight brown spot and three blast entries in the ZIP. No single ZIP entry linked both fitted and evaluated project IDs. Among the matched ZIP members the maximum orientation-adjusted correlation across those partitions was 0.804. This check gives no evidence of direct fit-to-evaluation duplication through this archive, but cannot establish independent plants. None of the separate 420 healthy and 474 blast screening photos matched. Five development-only matches were three brown spot and two blast IDs.

## What was reviewed

The 33 overlapping RiceSeg fit IDs (local) came with supervision in the handoff. The partial-outline review records establish no individual user approval for these 33. Their absence from that ledger cannot establish whether they were viewed elsewhere. Multi-leaf framing was possible with these inherited images.

The first approval file (local) records acceptance of BD0402, BD0421, BD0613, BD0673 and BD0939. It records Hasan0176 as revise with a note accepting it and an action of confirm. The next approval file (local) lists Hasan0176 as confirmed and Hasan0177 and Hasan0181 as second-round acceptances. Those decisions concerned the partial annotations under project IDs. They do not imply anyone reviewed the Zenodo release or approved a single-leaf-only rule.

## Visual evidence and trace

First 32 comparisons (local) · Remaining comparisons (local) · Changed upper corner (local). Left is the Zenodo JPEG. Right is the aligned project image. The final pair on sheet two, narrow_brown_spot(41) versus RB14, is a rejected shape resemblance. A labels identify A members. M labels identify additional fit members. dev and eval48 denote other roles. Only the 60 accepted pairs appear in matches.csv (local). This file lists project and ZIP paths, hashes, original pre-compaction hashes where recorded, transforms, decisions and membership flags.

Run ledger (local) · 1,449 project images (local) · 773 archive images (local) · source ZIP (local) · [archive integrity](../Zenodo21140529/README.md) · reproduction script (local).

## Method

1. Compared each run's exposure IDs against the supplied training manifest and joined SHA-256 to the 507-image master roster (local). This combines 477 past fit records and 30 original development records, with later reassignment for M. Added the separate 48 and 894 evaluation rosters (local). Re-read only the referenced files from the project and Rice_handoff.zip. Checked their raw digests. Evaluation data stayed separate. No sealed test images were opened.
2. Verified the ZIP SHA-256 against the prior integrity record and all 773 member hashes. Compared original JPEG hashes, RGB hashes of decoded EXIF-oriented frames, and the earlier high-resolution digest fields on matched Boxes and Photos records. None coincided with the archive files.
3. Compared every archive image with every project frame by Pearson correlation on 40 × 40 grayscale thumbnails under four right-angle rotations and horizontal reflections. Also checked five windows covering each outer 65% and the central 65% square. Reviewed all 60 pairs above 0.90 full-frame. Of those, 58 exceeded 0.99 and showed the same lesions, edges and background. The two extra brown_spot(173) pairs shared the same leaf but had a changed upper corner. Their full-frame correlations were about 0.922, with greater than 0.9997 on the lower 65%. Lower two-thirds RGB correlation exceeded 0.9984 at 300 × 300. No other pair exceeded 0.985 on any tested window. This method can miss other crops, local warps, small subregions and adjacent frames.
4. The recorded sources and dates support a content overlap claim only. [Sethy's images](https://data.mendeley.com/datasets/fwcj7stb8r/1) date to 18 July 2020. [Hasan v2](https://data.mendeley.com/datasets/hx6f852hw4/2) dates to 27 November 2023. [RiceLeafDiseaseBD v1](https://data.mendeley.com/datasets/86s4jzj2m4/1) dates to 19 February 2026. [Zenodo](https://doi.org/10.5281/zenodo.21140529) dates to 2 July 2026 and the [project-linked RiceLeafDiseaseBD v3](https://data.mendeley.com/datasets/86s4jzj2m4/3) to 1 September 2026. These dates do not establish which release copied from which, or the first publication of each individual photograph.

To reproduce from the project root, run the local Python script with Pillow and NumPy installed and the original handoff in Downloads. It reads images and manifests and writes audit tables, score arrays and comparison sheets in this folder only. The fitted-model conclusions cover the documented project runs, excluding generic model pretraining, any training performed by others and unrecorded runs.
