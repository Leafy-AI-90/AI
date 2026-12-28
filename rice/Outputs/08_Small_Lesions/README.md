# Rice blast | Small lesion review

**Paused for annotation review.** No training, new checkpoint, threshold change or sealed test evaluation occurred in this pass.

Interactive review (local) · All 95 annotations with file paths and notes (local) · Compare old and new labels (local) · [Review priorities](Boundaries/REVIEW.md) · Two models on all 116 regions (local)

## What to vet

One selected visible spot per photo. The cyan contour sits immediately outside the proposed visible body including the pale center and dark rim. Diffuse yellow halos, cast shadows and leaf veins are outside scope. A second spot on the same leaf may be unmarked. The unlabelled area is unknown. These AI traces are pending human review.

Use the left unmarked image and the right outline together. Accept if the target is complete, revise with a correction if an edge is wrong and reject if the spot is unsuitable. Ten records remain held for a possible repeat or uncertain extent. Save the decisions CSV before closing. The sheet includes a mask hash so decisions can be checked against the exact reviewed version. Alternatively, explicit approval of the 85 drafts with any named exceptions can be given in chat. No unchecked records are automatically approved.

| Collection | Traced | Pending | Held | Pending under 32 px at 128 | Image source |
|---|---:|---:|---:|---:|---|
| Rifat (local) | 15 | 15 | 0 | 15 | Original files |
| RiceLeafDiseaseBD (local) | 35 | 35 | 0 | 24 | 384 px compact previews |
| Hasan (local) | 45 | 35 | 10 | 4 | Compact previews up to 448 px |
| Total | 95 | 85 | 10 | 43 | One contour per photo |

Check BD0964 for merging. Compare Hasan0074 with held Hasan0078. Review Hasan0134, 0141, 0177, 0250 and 0273 alongside the previous interiors. The earlier context crop cut off Rifat0120. Its new mask uses the original full photo. Rifat0318 is the only draft that maps to four pixels or fewer on the legacy grid. The smallest targets are still underrepresented.

## Why 7 of 116

Both models saw 256-square RGB inputs and were evaluated on a 128-square grid. The historical definition of small is an eight-connected reference region of 1–31 pixels. The old evaluator assigns regions one to one to maximize total IoU and then accepts assignments with intersection over union at least 0.50. The 116 small regions came from 14 photos. They are components of the reference masks, without confirmation of 116 independent lesions. Two photos, PS78 and PS77, account for 51.

| Region area in evaluation pixels | Count | Encoder matched | All95 matched |
|---|---:|---:|---:|
| 1–4 | 52 | 0 | 0 |
| 5–15 | 39 | 2 | 2 |
| 16–31 | 25 | 5 | 7 |
| All small | 116 | 7 | 9 |
| 32 and above | 104 | 45 | 45 |

The encoder touched 37, matched 7, partially overlapped 30 and missed 79 entirely. All95 touched 35, matched 9, partially overlapped 26 and missed 81 entirely. A one-pixel displacement can remove all overlap for a one-pixel reference. The small regions contributed 1,058 of 28,696 reference pixels, only 3.69%. Scoring by pooled pixel overlap rewards large regions. Training used dense pixel and per-image Dice losses plus weak labels, and optimized no explicit small-region score. The previous partial masks marked interiors with sparse clear patches. Errors at the outer boundary were frequently unpenalized.

At a retrospectively examined cutoff of 0.50 the encoder matched 8 instead of 7. Unmatched predicted regions on all 30 blast-labelled photos rose from 108 to 130. Lowering the cutoff alone did little. This is an analysis of stored probabilities. It cannot quantify the causal gain from higher resolution. At 512 square the same references yield 239 total components versus 220 at 128. A new comparison needs fixed target identities.

Region measurements (local) · Threshold diagnostics (local) · Reference scaling (local) · Training image exposures (local)

The 116-region image sheet shows each target in cyan followed by encoder and All95 predictions in pink. “Partial” means some pixel overlap without a qualifying match. All cases are shown in the original evaluation order.

## Actual image counts

Counts below are reconstructed from the historical seeded image samplers through the selected epoch. The prior run02 checkpoint used 151 distinct photos in its selected six epochs. Starting from those weights, the encoder continuation had 157 distinct photos in its first five epochs, 70 blast and 87 brown spot. All95 had 256 in ten epochs, 71 blast, 90 brown spot and 95 partial blast examples. Counting the inherited photo IDs once across both stages yields 162 and 257 respectively. Counts describe photo IDs. Independent leaves or plants cannot be established. The earlier numbers 164 and 259 describe eligible pools. Rotations and repeated draws are excluded.

## Proposed benchmark after approval

- Start the controlled experiments from run02, which does not include the 95 weak additions. Keep identical splits, train on every accepted photo and log actual coverage. The proposed pool is 71 blast masks, 93 competing brown-spot masks and up to 85 approved target contours. This gives **249 distinct photo IDs at most**. The 95 are replacements for the prior weak labels, never separate extra copies. The ten withheld IDs are excluded.
- Compare 256 and 512 inputs with identical data, augmentations, optimizer step counts and one visit to each eligible image before repeats. First test improved boundaries at 256. Next isolate 512. Then evaluate targeted crops as a separate experiment with background controls and sliding-window inference that has no access to reference coordinates. Use reviewed negative patches and verified clear borders only. Never count unreviewed exterior pixels as background.
- Use the 30 development images to choose thresholds. Preserve the 48-photo benchmark with the original 30 blast and 18 brown-spot cases. Run both frozen reference checkpoints, encoder and all95, alongside new candidates. Keep the historical 116 fixed for comparison. Also report results on a common higher-resolution grid for all models with its own denominators. Measure region recall by size, region precision, duplicate predictions, unmatched regions per photo, pixel IoU and brown-spot overlap. Recheck the same 420 healthy-labelled and 474 blast-labelled image screen. Keep the 22 reserved test entries sealed.
- Real higher-resolution data is a separate requirement from a larger input tensor. A 512 run can use current sources after approval. It cannot recreate missing texture in the compact previews. The two public collections did not yield full-resolution replacements in this pass. Originals required for a native comparison (local) lists the 70 eligible compact images, their filenames and expected hashes. Match any originals to their existing IDs and verify the mapped outlines before use. Local Rifat originals are already available.

## Image credits

[Mehedi Hasan, Sonia Khatun, Md. Abu Raihan and Abdul Hasib Uddin](https://data.mendeley.com/datasets/hx6f852hw4/2) · [Mohammad Mehedi Hasan Munna et al.](https://data.mendeley.com/datasets/86s4jzj2m4/3) · [Shakhawath Hossain Rifat, Tanvir Almas Layes, Afif Hasan and Mayen Uddin Mojumdar](https://data.mendeley.com/datasets/vwv3nry3wr/1). [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Review copies are cropped and resized with new AI-generated visual annotations. No author endorsement or expert verification is implied.
