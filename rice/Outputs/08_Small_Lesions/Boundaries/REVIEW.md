# Target boundary review

All 95 photographs were previously used in the all95 checkpoint. There are **85 drafts for human review** and **10 holds**. No masks are approved and no model was trained in this pass.

| Source | Drafts | Holds | Review |
|---|---:|---:|---|
| Hasan close-ups, compact source | 35 | 10 | Labels (local) · 1 (local) · 2 (local) · 3 (local) |
| Bangladesh boxes, 384-square previews | 35 | 0 | Labels (local) · Paired crops (local) |
| Rifat, original photographs | 15 | 0 | Labels (local) · Paired crops (local) |

The complete table (local) lists every image, mask, reason, file hash, source dimensions, area and grid projection. The two workers used the compact photographs. The lead traced the Rifat originals and reviewed the three sets. These are AI visual estimates. Each 255-valued area represents the selected visible body, including the pale interior and dark margin when visible. Diffuse yellow halos were excluded. Zero pixels outside the target remain unknown. Other spots may be present. The masks cannot be used as exhaustive whole-frame negatives.

## Review priorities

- Check eight disagreements (local) where less than 85% of the previous partial mark is inside the revised target. Three are already held. Inspect Hasan0134, 0141, 0177, 0250 and 0273. The earlier weak annotation sometimes extended across a vein, a leaf edge or an adjacent spot.
- Hasan0078 is held as a possible repeat of Hasan0074. Nine further contours are held for ambiguous extent, including marks at leaf edges. Reasons are in the table.
- BD0964 may show two adjoining spots. BD0198, BD0592 and BD0772 have soft margins. Rifat0060 is only 11 by 22 source pixels. Rifat0120 extends beyond its previous context crop, so its new mask uses the full source frame.

## Mechanical checks

All 95 image hashes matched the original fitting records. Masks match their source dimensions, use only values 0 and 255 and each contains one connected uncut target. None overlaps the previously marked clear patch after coordinate mapping. This does not establish diagnostic identity, boundary accuracy or individual plant independence.

Grid projections (local) use full-frame nearest-neighbour mask resizing. Of 85 draft targets, 43 occupy fewer than 32 pixels at 128 square and 5 do so at 256 square. Numbers at 512 square show only geometric scaling. Enlarging a compact preview cannot reconstruct lost detail. These photographs are training candidates, separate from the 116 small benchmark regions.

[Verification code](verify.py) · [Disagreement code](disagreement.py) · [Original credits](../../01_Report/Journals.md)
