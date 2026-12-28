# Single-leaf style review

Compare 13 photos with the training set (local) · Direct comparison (local) · Overview (local) · Source records and hashes (local) · Visual checks (local)

These are Huy Minh Do’s [Rice Diseases Image Dataset v1](https://www.kaggle.com/datasets/minhhuy2810/rice-diseases-image-dataset/versions/1) release files, labelled Healthy by the source. The 14 examined photos each show one blade against pale paper. N0003 was left out for softer detail. The photos were processed before publication. The gallery displays unchanged source files, with no crops from the previous queue.

Look for one clear focal rice blade, both margins visible over most of its length and enough detail to see leaf texture. The comparison uses the full source frame. Select the training reference on the right or open either photograph for closer inspection.

**Style match**, **Mismatch** and **Unsure** record framing only. **Reset** returns the current photo to Pending. None of these decisions approve a training image, verify leaf health or create a leaf mask. No model was changed.

Use **Export JSON → Download JSON** to keep `Single_leaf_style_2a6a2a7412.json`. The backup includes every photo, including pending decisions. If downloads are blocked, use the manual backup. Local autosave depends on the browser. **Import JSON** accepts this batch only.

## Historical training photos

Review all 477 (local) · Only the 218 healthy-labelled photos (local) · Zenodo visual matches (local) · [Per-run records](Historical/README.md)

These separate retrospective decisions do not revise past annotation reviews. The composition audit (local) identified 191 historical healthy-labelled photos with multiple blades, 17 with one dominant blade amid other vegetation and 10 isolated single blades.

## Training references

Target examples (local) · Reference IDs and hashes (local) · Random sample (local) · Sample IDs and hashes (local)

The target sheet contains nine whole frames selected for one prominent blade. The random sheet samples 24 full-mask blast images, 24 healthy-labelled images and 24 approved partials with seed 19. Both sheets use the actual aspect-preserving training inputs from the multiscale fit split (local). The random sample shows older healthy examples with several blades. The target is the stricter single-blade framing requested for this review.

## Prior batch

All 402 previous review photographs are excluded from training (local) following the batch rejection. This exclusion is recorded separately from any browser decisions. No prior files were changed. The additional 173 originals previously set aside are outside this queue too.

## Zenodo 21140529

Healthy and blast photo examples (local) · Archive checks (local)

The independent [full archive inspection](Zenodo21140529/README.md) found zero eligible single-leaf close-ups in 110 healthy-labelled files (local). The illustrated healthy scenes show several blades in a canopy. Nearby blast examples often show one blade in close-up. Mixing these groups without checking framing could let a model use scene type to distinguish labels. The archive is separate from the style queue.

[Independent audit](Audit/README.md) · [Additional datasets](NewSources/README.md) · [Separate Zenodo 21140529 inspection](Zenodo21140529/README.md)
