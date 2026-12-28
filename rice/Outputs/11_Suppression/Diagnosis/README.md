# Healthy-labelled alerts | Visual review

Open the 123-photo gallery (local) · Example triptychs (local) · All reviewed rows (local) · Full screen (local)

**The reference rule flagged 123 of 420 healthy-labelled photos and 452 of 474 blast-labelled photos.** The leading visual cue was an edge or tip, observed in 62 of 123 healthy alerts. A further 22 included a distinct coloured spot. These observations describe what the model marked. They do not establish whether a leaf was healthy, whether a spot was disease-related or what caused it.

## Verification and scope

- Rebuilt the earlier guard using the saved 512 and 256 predictions, without the new weights. Matched all 894 rows of the historical controls (local) in their original order. A positive frame requires an eight-connected component of at least eight pixels in the 128-square output. The extra suppression of weak single pixels in the guard cannot change that outcome.
- Inspected every flagged healthy-labelled photo using a whole-image thumbnail, an enlarged unmarked crop and the raw thresholded prediction. The cyan outline shows raw 512 scores at or above 0.90 on the 128 grid, including any adjacent smaller activations. The area refers to the largest component. Some photos have several marks. The visual review assigned one dominant cue per image. These are approximate AI descriptions, with no pathological confirmation or automatic relabelling.
- Each photo ID and path was linked back to the earlier screen file (local). All 123 gallery source hashes and triptychs were verified. Links, filtering and CSV export were checked with a simulated browser DOM. In the gallery, click a triptych to enlarge it and use the source link for the entire photograph. Export checks before closing. This review leaves training and benchmark labels unchanged.

## Why the alerts pass

Raw 512 scores alone flagged 136 healthy-labelled and 456 blast-labelled photos. The rule additionally requires a 256 model peak of at least 0.50 anywhere in the image **or** a 512 peak of at least 0.99 anywhere. With the earlier 512 scores used for both generation and support, a 0.70 support check always succeeds on a 0.90 component.

| Evidence | Healthy alerts | Blast alerts |
|---|---:|---:|
| Both gates | 97 | 432 |
| Only 256 context | 11 | 10 |
| Only 512 override | 15 | 10 |
| 256 score below 0.50 throughout the largest component | 35 | 35 |
| Median largest region in pixels | 19 | 63.5 |
| Largest region of 8–15 pixels | 41 | 23 |
| More than one qualifying region | 51 | 335 |
| Median peak 512 score | 0.9980 | 0.9997 |

The first three rows partition the alerts. Later rows describe overlapping properties. The 256 peak lies inside the largest 512 component on 77 of 123 healthy flags. In 15 frames that largest region reaches within two pixels of the image boundary. A leaf margin often lies well inside a photograph. High network scores can accompany clear edge errors.

## Visual categories

| Dominant cue | Reference | After bright_union | Interpretation |
|---|---:|---:|---|
| Margin | 53 | 50 | Leaf outline, background bleed, chipped edges or marginal discoloration |
| Tip | 9 | 6 | Tapering end, tip colour or blur |
| Focal spot | 22 | 22 | Discrete visible dot or oval. Review the source label |
| Longitudinal | 19 | 19 | Vein-like lines, stripes and elongated discoloration |
| Pale surface | 10 | 9 | Pale flecks, scratches, highlights or openings |
| Object-like | 6 | 6 | Possible debris, non-leaf material or attached surface feature |
| Faint patch | 4 | 4 | Diffuse, low-contrast region |
| Total | 123 | 116 | 452 blast-labelled flags in each comparison |

The six first (local), second (local), third (local), fourth (local), fifth (local) and sixth (local) sheets preserve the review order. Residual counts (local) and per-ID outcomes (local) cover the suppression options available at the time of verification.

The combined **bright_union_debris** rule retained 115 of the 123 healthy-labelled alerts and all 452 blast-labelled alerts. Compared with bright_union, the only additional reduction was one object-like case, leaving five in this category. All counts refer to the same exploratory screen. The 115 residual cases include 56 margin or tip examples and all 22 focal spots.

## Why broad rejection is unsafe for this task

A descriptive proxy marked the largest region when any of it was within two pixels of a light neutral area. A neutral pixel had RGB channel spread at most 24 and mean above 128. This proxy captured 61 of the 62 reviewed margin or tip cases. It also occurred on 253 of 452 blast-labelled alerts. Treating any edge proximity as disqualifying risks discarding real marks. Requiring a larger region or dropping all streaks has the same difficulty. The broad rim test reduced healthy-labelled alerts to 109 but also reduced blast-labelled flags to 448.

The [detached-object diagnostic](detached_protocol.md) was fixed before its own evaluation after inspecting this screen. It suppressed no full frames in 894 screen and 48 segmentation photos. Healthy0134 illustrates the reason. Its 51-pixel main mark is detached from the green blade, yet another three predicted pixels touch supported areas. A whole-frame safeguard retains the alert. Healthy0600 shows a tan object next to the blade with possible contact. The rule cannot reliably segment that boundary. See object evidence (local). These observations are exploratory.

## Source and repetition limits

All 894 files belong to one [Rifat et al. data collection](https://data.mendeley.com/datasets/vwv3nry3wr/1), also represented by separate photos in training. They have distinct SHA-256 values. A 32-square grayscale correlation check across rotations and reflections found a nearest visual neighbour at 0.98 or higher for 13 of 123 healthy alerts and 64 of 452 blast alerts. Common backgrounds and leaf orientation can produce this without duplicate photos. Neither independence of leaves nor field-level generalisation has been established.

Rifat, Layes, Hasan and Mojumdar. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review images are resized, cropped, arranged and annotated copies. No model was fitted in this diagnostic work, no photo IDs entered a decision rule, and no screen labels were changed.

