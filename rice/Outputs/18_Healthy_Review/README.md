# Healthy rice photographs for review

Open the review app (local) · Preview every source (local) · Browse 21 contact sheets (local) · Inspect the first sheet (local)

**402 pending candidates. No pre-approvals or training.** The dataset labels describe whole photographs. They do not verify plant health or provide leaf outlines. A leaf-first segmentation stage still needs reviewed pixel masks.

## Review

1. Open **Review.html** locally and keep this folder together. Select a thumbnail or search for an ID. Inspect the whole scene, including margins, tips, spots, damage and neighboring leaves. Click the photo to zoom, drag to pan or select **Open original**.
2. **Approve** a credible healthy rice candidate. **Reject** an unsuitable image. **Hold** anything uncertain and note why. **Leaf only** is a Hold for possible later outline annotation. It does not count as healthy.
3. Choose **Export decisions → Download JSON**. Keep `Healthy_review_175620e7ed.json` for handoff. It includes pending rows even when the list is filtered. Use the manual backup text if downloads are blocked. CSV is a spreadsheet copy.
4. **Import** checks the batch fingerprint, image IDs and hashes before asking to replace decisions. Use one tab. Browser storage is local and can be unavailable for file URLs. Back up before switching browsers, moving files or closing the review.

Arrow keys navigate. A approves, R rejects, H holds, L marks leaf only and U restores Pending. F expands, + and − zoom, and 0 fits. Notes survive decision changes.

The filter under **Audit notes** identifies 13 files visually similar to prior project photos, 10 with similar framing in this batch and 2 with possible exposure issues. These overlap across 17 photos. They require inspection. Similarity alone does not establish duplication. A separate capture ledger (local) lists 10 pairs recorded within eight seconds on the same camera model. Check for repeated scenes before counting them separately.

## Sources

| Collection | Source label | Stated license | Pending |
|---|---|---|---:|
| Azis, Fadlil & Sutikno \| expert set | normal | CC BY 4.0 | 61 |
| Munna et al., RiceLeafDiseaseBD v3 | Healthy | CC BY 4.0 | 40 |
| Paddy Doctor (Project AgML) | normal | CC BY 4.0 | 193 |
| Rimi and Chowdhury, RiceLeafBD (2025) | Healthy Leaf | CC BY 4.0 | 80 |
| Vallejos Rodríguez \| Copallín v1 | healthy | CC BY 4.0 | 28 |

Photo manifest and SHA-256 (local) · Dataset credits (local) · Audit decisions (local) · Excluded originals, view only (local)

173 photos are shown separately for inspection, including the Hasan and IoT collections. These have no approval controls and never appear in decision exports. Source-specific provenance and exclusions are documented below.

[Journals](Journals/README.md) · [Field](Field/README.md) · [Archives](Archives/README.md) · [Audit](Audit/README.md)

## Reproducibility

Batch SHA-256 `175620e7ed2ab31e853279aec6e286897424efbc749be9a137aea5c543dfafe2`

The offline gallery embeds this manifest. Originals stay in the source folders. Thumbnails use EXIF orientation where present. [Build script](Tools/build_review.py) generates previews, contact sheets and the app. [Package checks](Tools/report.py) validate files, gallery membership and links. [Isolated logic tests](Tools/qa.cjs) exercise navigation, filters, notes, state restoration and export/import without opening a user profile.

The JSON schema is `leafy.healthy.v1`. Join by ID and SHA-256 against the manifest. Only an explicit `Approved` decision with `leaf_only=false` can identify a healthy candidate. Approval alone does not initiate training.
