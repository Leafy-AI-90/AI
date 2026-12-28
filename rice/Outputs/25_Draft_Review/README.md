# Rice blast | Draft outline review

**Open the review (local)** · 92 region notes and flags (local) · 19 trigger findings (local) · [Why 15 blast alerts were lost](Blast/README.md)

All **107 cases on 85 photos** await your review. The outlines are visual drafts. A photo label or earlier alert cannot establish the cause of a mark. Untraced pixels remain unknown. No drafts have entered training.

## Vet the drafts

1. Open 92 regions (local) or 15 blast photos (local). Keep the numbered Outputs folders together so the page can load the originals.
2. Toggle **Draft outline** and **Old alert** separately. The old alert is orange in the review and pink on the blast comparison sheets. Inspect the whole blade, then zoom into each mark. On blast photos, you can record the overlap of each old alert separately.
3. One decision covers all marks in a case. Use **Accept outline** or **Accept outlines** for usable boundaries. Describe corrections in the notes before choosing **Needs changes**. If no draft exists, use **Needs tracing** to flag a visible mark. For an unrelated feature, choose **No lesion** or **Agree, no lesion**. Use **Unsure** when the image is ambiguous.
4. Use **Export backup** before closing. One JSON file preserves both tabs. **Import backup** restores those decisions and notes.

## Where to look first

**Regions.** Of 8 previously unsure and 84 possible-lesion regions on 70 healthy-labelled photos, 81 have 88 proposed outlines. Nine remain unsure without outlines. Two appear unrelated to the leaf, a fingertip (local) and backing sheet (local). Six outlined cases have low visual confidence. Inspect the three marks that extend beyond the earlier crop on Healthy0445 (local), Healthy0031 (local) and Healthy0425 (local). Five outlines reach the photo edge.

**Blast photos.** Each of the 15 has at least one distinct mark. The 19 old triggers show 14 clear overlaps, one partial overlap, two uncertain overlaps and two misses. Of 33 distinct and 12 tentative outlines, 17 distinct and 10 tentative outlines lie entirely outside the triggers. Seven photos have at least one distinct mark outside every trigger.

- **Check localization first** on Rifat0204 (local) and Rifat0696 (local). Their only triggers miss all drafts. On Rifat0198 (local), only a tentative edge patch overlaps.
- **Check the photo veto** on Rifat0166 (local). Seven rules suppressed a photo with a clear overlap. On Rifat0295 (local), the first trigger reaches just a short section of the long streak. The rule audit (local) records the score and cutoff for each decision.

## Data and checks

All 133 polygons and observations (local) · Polygon measurements (local) · Validation (local) · [Rebuild the manifests](QA/check.py)

The draft JSON contains no approvals. It is separate from the review backup. Paths start at this folder. Each polygon closes from its final point to its first. Coordinates are continuous `[x,y]` in the EXIF-oriented original, measured right and down from the upper-left edge. Scale by displayed width and height divided by their original dimensions. Two Healthy0384 (local) vertices lie on the lower edge at y = 1944. Clip raster indices to width − 1 and height − 1.

All photo hashes, oriented dimensions, case IDs and 111 mask references checked out. Every polygon has positive area, stays within the photo and has no self-intersections or overlaps with other drafts on that photo. All 88 region outlines intersect their assigned alert. Fractions use the shared pixel count divided by the named area, after nearest-neighbour projection of each 128 × 128 mask and Pillow polygon fill. Tiny marks are sensitive to rounding. These checks measure geometry and file integrity only.
