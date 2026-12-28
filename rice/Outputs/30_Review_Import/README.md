# Editable review import

Case decisions (local) · Photo manifest (local) · Validation counts (local) · Original export (local) · Pasted fragment (local) · [Importer](import_review.py)

All 107 cases refer to the same 85 original photographs and 111 historical alert masks in the editable review (local). The pasted text matches the first 7,041 characters of the download after CRLF normalization. It stops during the second case. Only the complete JSON supplied decisions. Each saved source file has a pinned SHA-256 digest.

| Decision | Healthy-labelled regions | Blast-labelled photos | Used cases |
|---|---:|---:|---:|
| Accept | 55 | 9 | 63 positive |
| No lesion | 18 | 0 | 18 negative |
| Needs changes | 9 | 6 | 0 |
| Unsure | 10 | 0 | 0 |

The 63 usable acceptances cover 80 outlines on 54 photos. Of those photos, 45 have a historical Healthy label. The review establishes visible possible lesions only. The source label and the review cannot determine disease etiology. All 19 optional overlap judgments for the Blast alerts were blank. No accepted case had an empty outline set.

## Scope and conflicts

* **Healthy0275-R02** was accepted with a note requesting a circular lesion be added. Its entire footprint and trigger remain unknown. The separate R01 acceptance is unchanged.
* **Healthy0436-R02** explicitly rejects the outlined position and mentions a stripe elsewhere. Only that rejected outline is negative. The independently accepted R03 remains positive. Notes never supply coordinates.
* **Healthy0576-R04** contains the only saved edit, with two outlines. Its Unsure decision keeps both out of training. All Needs changes cases remain unknown, including partial approvals in notes.
* Healthy0392-R01 had a low-confidence draft. Rifat0166 and Rifat0419 included three tentative draft outlines between them. The reviewer accepted all outlines in each case. The manifest retains the draft flags.
* Four photos contain both positive and negative masks. No positive pixels overlap previous approved negative triggers. No assigned pixels intersect ignored case supports or their triggers. The importer checks and stops on such a collision.

## Mask contract

Read the original with Pillow `ImageOps.exif_transpose` and use the full-size, single-channel PNG as integer class IDs. All CSV paths begin at the project root. Keep labels discrete during resampling and use ignore index 255. The PNG convention differs from binary masks where white means lesion.

| Pixel | Interpretation | Count |
|---|---|---:|
| 1 | Accepted outline | 119,614 |
| 0 | Local No lesion judgment | 85,059 |
| 255 | Unknown or excluded | 236,096,797 |

Ten negatives use the rejected polygon only. For eight explicit No lesion decisions without a polygon, the trigger is the sole localized support and is projected by nearest neighbour from 128 pixels per side. These cases carry `no_lesion_trigger` in `mask_basis` for separate analysis. Polygon fill follows the earlier draft QA convention in original pixel-edge coordinates. Seventeen masks are entirely unknown. Filter for positive_pixels + negative_pixels > 0 before computing a supervised loss. The older approved negative pool remains separate.

Use `action` for eligibility in the case table. The `decision` column preserves the raw value. The historical group, role and verdict fields support split isolation. Keep the same group together across all crops and transformations. This manifest includes earlier audit and regression images. It grants no claim of independent test status.

## Recheck

Run from the project root. The check rebuilds both review baselines in memory, verifies the 107 immutable records, 85 image digests and oriented sizes, 111 triggers and all polygon geometry, and byte-compares the rasterized masks and manifests. Omitting `--check` recreates missing derived files while refusing changes to existing files.

```powershell
$env:PYTHONPATH = 'RicePilot/Training/.deps'
.\PostTraining\.venv\Scripts\python.exe -B .\Outputs\30_Review_Import\import_review.py --check
```
