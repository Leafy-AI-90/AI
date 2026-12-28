# Phone inference specification

Status: proposed. No chain has been implemented or validated.

## Select visible blade

1. Correct EXIF orientation once. Keep original RGB and its dimensions. Resize full frame to 256 × 256 for leaf inference. Undo independent horizontal and vertical scaling on probability map before measuring distances. Apply 0.85 cutoff in original coordinates.
2. Split foreground into connected components. Prefer component under centre reticle. Otherwise choose largest visible component and ask user to confirm. Reject empty, branching or merged masks and request isolated blade if several blades touch. Semantic segmentation cannot separate touching instances reliably. For rice, reject obvious sheath or stem inclusion. Public bok choy labels describe entire plants. Do not display individual blade severity for such masks.
3. Use visible component only. Flag frame cuts. Never infer hidden area. If substantial occlusion or uncertain boundaries prevent reliable selection, request another photograph.

## Normalise scale

Estimate width in original pixels using median full cross section perpendicular to local centreline over middle 50% of visible length. Exclude sections clipped on either side or crossing multiple foreground runs. Require sufficient valid sections or request another photograph. Crop bounding rectangle with 10% of measured width as margin on each side, clipped to image bounds.

Use **128 px** as provisional standard width. This places approximately 1 blade width plus 64 px context per side in centred 256 px tile. It leaves room for curvature while preserving more detail than fitting full length into 1 tile. Apply isotropic scale 128 / measured width to crop, with bilinear RGB and nearest neighbour binary mask. Preserve inverse transform. Reported lesion diameters alone cannot establish optimal blade width. Compare candidate widths on independent photographs before release. Normalising blade width cannot remove biological differences in lesion size.

## Lesion inference and severity

Tile scaled crop at 256 × 256 with stride 128. Pad short edges, record valid pixels and include last tile at each far edge. Apply existing lesion preprocessing and model to each tile. Average overlapping probabilities using positive centre weighted windows. Remove padding and map stitched probability field back to original crop. Apply locked lesion cutoff from deployed checkpoint metadata. Never count overlapping tiles twice.

Compute 100 × count(lesion AND selected visible blade) / count(selected visible blade) in original image coordinates. Reject zero denominator. Include lesions, dried patches and discolouration in blade area. Display “% of visible blade affected” plus crop flag. Do not extrapolate to entire leaf or plant. Validate chained severity against independently traced masks, including cut blades and cluttered frames, before interpreting this number.
