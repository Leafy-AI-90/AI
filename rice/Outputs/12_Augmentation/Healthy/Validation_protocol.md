# External validation protocol, University of Makeni

Freeze the Bangladesh training manifest at SHA-256 74edf5455d8b28703dfc3171f6c64f376ae95a20218912d99d2caee5ed64a064. Keep all Sierra Leone files out of training, hard-negative selection, thresholds and model selection.

Use the [Zenodo record](https://zenodo.org/records/17175416) healthy ZIP only. Verify length, repository MD5 and member CRCs. Preserve the original JPEGs. Reject matching project or Bangladesh healthy SHA-256 digests, and candidates with maximum 24 × 24 centred grayscale correlation at or above 0.90 to any available unsealed project image or Bangladesh healthy file, under eight square symmetries. The 22 sealed images are excluded by metadata only.

Use the publisher healthy class without cherry-picking clean appearances. Exclude plainly unrelated subjects or invalid images before inference, record exceptions and keep doubtful marks explicitly uncertain. A visible blemish alone is insufficient to alter a source label. Collapse duplicate digests. Link distinct files on the same camera model with original capture times at most 15 seconds apart or with whole-frame correlation at least 0.90 under the same transformations. Use connected components to avoid splitting chains. Choose one representative per component by lowest SHA-256 independently of the predictions. Report how many remain and note that groups may still share plants, backgrounds and camera sessions.

Use the same raw JPEG decoder, without EXIF rotation, for all evaluated checkpoints and policies as in the 894-photo screen. Gallery thumbnails alone use display orientation. This is a class-labelled alert-rate comparison. It cannot measure sensitivity, field specificity, segmentation correctness or the prevalence of rice blast.
