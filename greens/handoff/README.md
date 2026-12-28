# Choy sum · Leafy AI handoff

**28 December 2026 · Phase 3 · [474 proposals](../phase3/review/drafts.json) · [Review gallery](../phase3/review/Review-online.html) · [Results](../phase3/PROTOCOL.md)**

Branch `choy-sum-phase3-v1` in [Leafy-AI-90/AI](https://github.com/Leafy-AI-90/AI/tree/choy-sum-phase3-v1/greens). This snapshot is separate from main. All work for this experiment is under `greens/`.

## Resume here

The queue contains **473 new hand-drawn leaves and one proposed revision** on 47 existing photos. No Phase 3 proposals have been approved or used in training. The revision extends the base of W97847288 leaf 2 and replaces that one flagged draft only if accepted. The original decisions are locked in [the review snapshot](../phase3/data/review.json). Preserve version `48319aeae928`, parent hash and proposal order. A later review export takes precedence over the initial pending state.

1. Download the [linked gallery](../phase3/review/Review-online.html) as a file and open it in a browser. GitHub displays the source. The page reads photographs from Wikimedia Commons and iNaturalist. Use the offline build below if a publisher blocks browser loading. On the original workstation the full offline gallery remains at `greens/phase3/review/Review.html`.
2. Use **Selected only**, **Auto zoom** and **Auto next** on dense views. Export the updated JSON with **Export review**. Browser storage follows the file and browser. A new agent cannot see unexported local changes. Keep exports separate from the baseline review.
3. To check a later export, run `python -B src/assemble.py "path-to-export.json"` from `greens/phase3` with NumPy, Pillow and Shapely installed. The command reports counts and checks geometry without retraining. Integrate only explicitly accepted outlines in a subsequent run. Keep all views of one collection together.

## Clean checkout

```sh
git clone --single-branch --branch choy-sum-phase3-v1 https://github.com/Leafy-AI-90/AI.git
cd AI/greens
python -B handoff/restore.py
```

The default command checks the snapshot using only Python's standard library. Commands below run from `greens/`. Use an isolated Python 3.13 environment and curl. For the gallery, only NumPy, Pillow and Shapely are required. The full training environment additionally uses [the pinned packages](../requirements.txt) and OpenCV for diagnostics. Install Shapely and OpenCV using the versions in [the audit environment](../audit/requirements.txt) without replacing the training NumPy pin.

```sh
python -m pip install numpy==2.5.5 Pillow==13.0.0 shapely==2.1.2
python -B handoff/restore.py --offline
```

The offline build retrieves 49 pinned public renditions with hash verification and regenerates the 108 binary targets, guides and both offline galleries. `--reserve` additionally retrieves all 200 reserve photos and rebuilds Phase 2. Hash mismatches stop the build. Source availability is external. The original photos, unfiltered API responses, large upstream weights, third-party archives, caches and embedded-photo reports are excluded from Git. Source links and licence labels are in the [catalogue](../phase2/review/catalog.csv). Noncommercial and share-alike photos are present. Inspect each licence before reuse.

## Experiments and guardrails

- **Phase 1** reproduced whole-plant Shanghai bok choy segmentation. The [baseline protocol](../PROTOCOL.md) describes upstream files, frozen weights and results. Run `python -B src/acquire.py` to restore the upstream encoder and dataset with the project dependencies installed.
- **Phase 2** audited 249 retrieved photos against 575 archive photos and the earlier pilot. [Duplicate evidence](../phase2/sources/dedup.json) found no exact duplicates and one similar flower pair in reserve. The 111 original outlines received 108 accepts, two rejects and one flag.
- **Phase 3** tested tap-guided segmentation with 96 leaves for training and 12 held-out leaves. Mean IoU was 48.52% and Dice 64.13%. The separate [108-leaf checkpoint](../phase3/runs/full108/decoder.safetensors) has no independent score. Its decoder requires the Phase 1 encoder. After restoring photos, dependencies and weights, run `python -B src/diagnose.py` from `greens/phase3` to recompute validation from the model. No new model was fit during handoff.
- Three batches supplied 477 new manual candidates. [Cross-view screening](../phase3/guides/pairs.csv) flagged 24 pairs. [Four possible repeats](../phase3/annotations/holds.json) were withheld. Remaining data are clustered, with 346 proposals in one Philippine photo group. Leaves and photos are not independent field replicates.
- [Coverage](../phase3/review/coverage.csv), [geometry](../phase3/review/geometry.csv), [working notes](../phase3/README.md) and [cleanup record](../handoff/cleanup.json) preserve the decisions. Keep rice experiments separate. All existing rice files and branches are outside this change.
