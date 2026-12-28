# Leafy AI · Phase 2

Review the 111 leaf outlines (local build) · Inspect the 200 reserve photos (local build) · [Source and disposition register](review/catalog.csv)

**All 111 decisions start pending. No training, masks for training, or new split have been produced.** These are candidate choy sum photos for tap-guided segmentation. The source descriptions and the species identifications have not been independently verified. These photos do not include paired sensor readings.

## Review workflow

1. Open **Review.html** in a browser. It contains its own photos and works offline. The separate reserve index uses the adjacent local folders.
2. Select a photo and a numbered blade. Yellow marks the selection. Use **Zoom to leaf**, drag to pan, and **Hide outlines** to inspect the photograph. The circle marks the proposed tap. Check the blade margin, occlusions, tip, base and crop identity. Do not count the petiole or a neighbouring blade. Unmarked foliage is unlabeled.
3. Use **Edit points** to drag vertices or the tap. Click the boundary to insert a vertex, right-click a vertex to remove it. **Add leaf** starts a new polygon. Select **Set tap** after the last vertex and click strictly inside. Every geometry change returns that leaf to pending.
4. **Accept** a usable blade. **Flag** uncertain species, uncertain margins, or a hole that needs its own inner boundary. **Reject** unusable or repeated subjects. Add reviewer notes per blade. **Next pending leaf** searches the entire collection and clears filters. Filter by low confidence or crop and damage cues for focused checks. The latter is a text-based aid, not a complete list.
5. **Export review** saves a JSON file with the photo IDs, checksums, decisions, notes, polygons and taps. Keep it with this version of the collection. **Import** validates that file before replacing decisions. Browser storage is local to a browser and location and can be cleared. An export is the portable record. No data is submitted by these controls.

## What was screened

| Source | Catalogued | Viewed | In review | In reserve |
|---|---:|---:|---:|---:|
| Wikimedia Commons | 234 | 223 | 35 | 188 |
| iNaturalist | 47 | 26 | 14 | 12 |
| Total | 281 | 249 | 49 | 200 |

Twenty-one iNaturalist records lacked an eligible photo licence. Eleven prepared-food records were screened out by metadata. The register covers candidate records selected from wider searches, not every search hit. Photos were visually screened on contact sheets. Three agents inspected 60 shortlisted photos individually across six batches. Eight had no retained trace at that stage. The agents hand-placed 126 outer boundaries and interior taps, reviewed overlays, and checked geometry. Fifteen repeated or suspected repeated outlines were withheld, removing three entire photos from the draft. The retained 111 outlines include 80 on 35 new photos and 31 on 14 earlier pilot photos. Confidence labels are subjective boundary assessments, with 43 high, 63 medium and 5 low.

### Limits that affect later modelling

- The objective is the **visible blade of the tapped leaf**. Each outline has one exterior ring. Small internal holes can remain filled. W97847398 leaf 3 and I173578829 need explicit damage review. Do not treat these contours as measured tissue area or infer nutrient readings from them.
- W52691284, the W7190349 series, purple-stemmed samples and several other photos have uncertain crop identity or mixed planting. Source categories alone do not confirm that every visible plant is choy sum. Field photos also include small, partially covered blades. Inspect at full zoom.
- The photos form **16 conservative groups** by observer or photographer with related Philippine field collections merged. That single group contains 27 photos. Distinct views of one plant can remain where different blades were selected. Some possible repeats were withheld conservatively. The photo count cannot be interpreted as independent plant count.
- Preserve all group boundaries. The six pilot validation photos in this queue retain their prior designation. The other pilot roles are provenance only. No training, tuning, or validation role was assigned in Phase 2.
- The draft contains 27 CC0, one public-domain-labelled, seven CC BY-SA and 14 CC BY-NC photos. Keep the photo-level credits and licence labels attached. Separate the noncommercial subset before considering a commercial use. Metadata and photos remain local. Do not publish raw source responses, which can contain location information.

### Source trail

- [Wikimedia Commons crop category](https://commons.wikimedia.org/wiki/Category:Brassica_rapa_subsp._chinensis_var._parachinensis), [SaySim in the Philippines](https://commons.wikimedia.org/wiki/Category:SaySim_in_the_Philippines) and related searches. Searches included choy sum, choi sum, parachinensis, caisim and regional names.
- [iNaturalist taxon](https://www.inaturalist.org/taxa/341953) and text matches. All 22 eligible taxon photo IDs had already appeared in the [earlier pilot](https://github.com/Leafy-AI-90/AI/blob/leaf-click-v1/data/greens_review.csv). A change in download resolution does not make a new observation. The pilot geometry was not reused.
- [Caisim](https://www.kaggle.com/datasets/cendekialuthfietanz/caisim) and [CaisimLeaf-Pest](https://www.kaggle.com/datasets/egirehani/caisimleaf-pest) reported unknown licences in the retrieved metadata. Neither archive was used. Openverse requests did not return usable listings. No claim of exhaustive web coverage is implied.

### Duplicate and quality evidence

[Whole photos](sources/dedup.json) · [Pairs](sources/pairs.csv) · [Leaf features](sources/leaf_matches.csv) · [Cross-view overlaps](sources/projected.csv) · [Withheld traces](annotations/holds.csv) · [Final geometry](review/geometry.csv)

The audit compared file and oriented RGB SHA-256 values and maximum correlation of 12 × 12 greyscale thumbnails across all eight square symmetries. Of 30,876 within-collection pairs, none matched exactly. One flower pair exceeded 0.92 and both are in reserve. All 143,175 comparisons with the 575 Phase 1 bok choy images fell below that threshold with no exact matches. Earlier pilot comparisons used photo IDs and file hashes.

Local feature matching on manual leaf interiors and photo correspondences within groups supplied additional candidates for visual comparison. These checks never generated outlines. The hold register uses original one-based batch leaf numbers. The geometry table maps them to current one-based gallery numbers. All retained polygons are simple, in bounds and non-overlapping by vector area and raster pixels. All taps are inside, with at least 7.9 preview pixels of clearance. Geometry checks cannot establish biological identity or boundary accuracy.

## Folder map

| Location | Contents |
|---|---|
| [review](review/) | Offline gallery, reserve index, full register, draft JSON, checks and counts |
| [annotations](annotations/) | Immutable agent batches A–F, their working checks and overlays, and manual hold decisions |
| photos (local build) | Downloaded source renditions by stable ID. I denotes an iNaturalist photo and W a Commons file page |
| queue (local build) | EXIF-oriented previews, maximum 700 px on the longer side, used for all traces |
| [sources](sources/) | Cached search responses, source metadata, credit, download URLs, hashes, contact sheets and matching evidence |
| [src](src/) | Collection, screening, visual comparison, gallery build and validation code |

Coordinates are integer preview pixels, origin at top left. The x axis points right and y points down. Map a preview coordinate to the oriented downloaded rendition using x × (width − 1) / (preview width − 1), with the analogous formula for y. The draft matches the preview grid. An edited export must be checked again before any conversion. Review version **3acb19ac8c3b** binds it to the image checksums and draft metadata.

### Rebuild and verify locally

Run from this folder in PowerShell using the existing greens environment and audit dependencies. No network is needed for these checks. Rebuilding replaces the generated gallery, so keep review exports separately.

```powershell
..\.venv\Scripts\python.exe -B src/dedup.py
..\.venv\Scripts\python.exe -B src/match.py
..\.venv\Scripts\python.exe -B src/align.py
..\.venv\Scripts\python.exe -B src/build.py
node src/test.cjs
..\.venv\Scripts\python.exe -B src/validate.py --test
```

To verify an actual export, replace the test flag with its quoted JSON path. The validator reads the export, checks its source files, confirms geometry and decision values, and reports counts. It neither trains a model nor changes the review file.
