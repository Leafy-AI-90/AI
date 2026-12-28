# Locked evaluation plan

The primary comparison is joint_veto against Leaf plus Tiny. Two ablations apply Leaf alone and Tiny alone. Both engineers work from training and development evidence. Freeze each implementation before scoring and prohibit follow-up fitting to evaluation outcomes. Preserve prior selections and use the full-resolution, EXIF-corrected RGB decoder.

## Inference

- Reproduce the Round 17 joint_veto control using the native Round 20 reference. Verify input hashes, cache order, model locks, every original screen flag and every reference prediction pixel on 48 mask pairs at both grids.
- A photo alerts if an eight-connected 128-grid region has at least eight pixels. Leaf can only clear an existing positive, at both grids together. Run it on every positive. Tiny can only add to a pre-existing alert and must preserve all existing pixels. Score both output grids on every eligible mask pair. For image-only data use the exact equivalent shortcut in which Tiny cannot change an image decision. No inferred precision on unlabeled pixels.
- Compute the combined arm by applying Leaf's frame veto to the Tiny result. A rejected photo cannot re-enter by adding proposals. A previously negative photo stays untouched at both grids. Log eligibility, reasons, affected IDs and pixel changes.
- Assess original cohorts first. Save the outcome before secondary checks on 28 frozen Round 20 Zenodo held photos. No comparisons prompt threshold changes. Archive labels are photo-level and the small, grouped samples preclude claims of field safety.

## Outcomes and safety checks

- Report separately whether healthy alerts fall below 108 of 420, every one of 451 previously positive IDs among 474 blast photos survives, and strict tiny target hits improve from 7/52 at 128 and 6/67 at 512. User objective also requires the original small-target IDs (39/116 and 33/133, including tiny) all retained. Report all larger target gains and losses separately. Neither count increases nor swaps can mask lost identities.
- With the prior assignment rule, eight-connected predicted and reference components are paired to maximize summed IoU. Credit pairs at IoU at least 0.5. Match references by image, resolution and component index. Small is <32 or <512 reference pixels, tiny is ≤4 or ≤64. Report precision for predicted components in each size bin against any strict reference match and the number specifically hitting a tiny reference. Also report additions without any reference overlap, unmatched additions, and added pixels inside/outside each mask.
- Pool positive-mask metrics over 30 blast photos, report brown spot control errors separately across the other 18. Use pooled IoU, boundary F1 (Euclidean tolerance 1/4 pixels at 128/512), split and merge counts, singleton and unmatched counts. Record photo/source concentration for tiny recoveries. Show visual changes without treating an image-level label as a mask.
- For engineering acceptance also require no larger lost matches, no increase in unmatched components, split or merge counts, no loss of pooled IoU or boundary F1 at either scale, and zero unmatched native singletons. Report any narrower gain separately. Do not change an operational default. All prior repeated-test and sample concentration caveats remain applicable.

