# Trigger evidence

Manifest (local) covers 108 Rifat healthy-label alerts in ascending photo ID. The 194 regions are eight-connected components of at least eight pixels from the filtered 128-grid decision before spatial and tiled edits. Each ID sorts by descending area, then top of bounding box, then left side, then scan order. File references are relative to this folder.

Masks/HealthyXXXX.png is the union of qualifying triggers. Regions/HealthyXXXX-R01.png isolates one complete component with holes. PNG masks are 128 × 128 grayscale, foreground 255, background 0. Area is in grid pixels. Peak is the highest raw A sigmoid value in the 4 × 4 source map cells for those pixels.

The grid box is half-open. Multiply x by EXIF-oriented width / 128 and y by height / 128 to map grid boundaries into the original. The image box rounds low edges down and high edges up. Use nearest-neighbor scaling for a visual overlay. Do not infer a lesion outline or diagnosis from any trigger.

Run extract22.py then masks22.py in the same Python environment as the Round 21 benchmark to reproduce the manifest, evidence and masks. masks22.py verifies the first review batch IDs and exact mask reconstruction.
