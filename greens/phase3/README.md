# Leafy AI · Phase 3

**[Open the new leaf gallery](review/Review-online.html)** · Inspect baseline predictions (local build) · [Training protocol](PROTOCOL.md) · [Photo coverage](review/coverage.csv)

## Review queue

The gallery starts with the proposed correction to **W97847288, original leaf 2**. Its taper extends farther down the stem in response to the review note. The dashed orange contour marks the previous proposal. This is a replacement candidate for the flagged leaf and must never count as a second leaf.

Three agents worked independently across the 49 existing review photographs. Their hand-placed polygons and taps were compared with the earlier edited boundaries. There are **473 new blades and one revised outline across 47 photos**. All 474 decisions start pending. Neither the predictions nor automated segmentation supplied boundaries for this queue.

| Batch | Photos inspected | New hand traces | Held | New in gallery |
|---|---:|---:|---:|---:|
| [A](annotations/A.json) | 16 | 42 | 0 | 42 |
| [B](annotations/B.json) | 16 | 208 | 0 | 208 |
| [C](annotations/C.json) | 17 | 227 | 4 | 223 |
| [Revision](annotations/revision.json) | Already in C | 0 | 0 | 1 replacement |

Two photos have no further reliably separable blade. W104384963 already had its focused leaf reviewed. Flowers, occlusion and clipped or damaged tissue make I173578642 ambiguous. Further distant blades, obscured bases and indeterminate fragments were left unlabelled. These are provisional outlines, including some small or coarse traces. A single exterior contour cannot subtract internal holes. A valid shape and a tap inside it do not prove a correct boundary or crop identity.

### Review controls

- Click a numbered leaf or its outline. Yellow is selected, cyan marks other pending leaves. Dashed green marks an accepted reference. Dashed orange and red mark flagged and rejected references. Reference outlines cannot be edited here.
- **Selected only** isolates the current proposal from other new outlines. **Hide reviewed** removes the locked overlays from view. **Hide outlines** reveals the source image. **Zoom to leaf** centres the selected leaf. Scroll to zoom and drag to pan. For the field scene W97847202 there are 83 new drafts. Use **Auto zoom** and **Auto next** for sequential review.
- **Edit points** enables dragging the tap and boundary. Click an edge to insert a point. Right-click a point to remove it. Editing geometry resets that outline to pending. **Add leaf** starts a manual outline, **Set tap** finishes it and a click inside places the tap. **Undo** restores a previous change within the session.
- Accept, flag or reject each new leaf. Enter notes where useful. Outside text fields, A accepts, F flags, R rejects, N moves to the next pending leaf, Z zooms and S toggles isolation. Next pending searches the full gallery. Avoid accepting uncertain species, merged leaves or indistinct edges.
- **Export review** saves a separate `Leafy-expansion-48319aeae928-*.json` file. Browser autosave is a convenience tied to the current browser and file location. The portable record is the JSON. Import checks the gallery fingerprint, parent export hash, source hashes, IDs, geometry and decisions. Phase 2 exports remain separate. This gallery cannot train a model or overwrite the Phase 2 decisions.
- The final validation command for a new export is `..\.venv\Scripts\python.exe -B src/assemble.py "path-to-export.json"` from this folder. It checks both vector and pixel overlap. It makes no changes to the review.

## Evidence and limitations

[Geometry register](review/geometry.csv) · [Photo register](review/coverage.csv) · [Duplicate candidates](guides/pairs.csv) · [Hold decisions](annotations/holds.json) · [Frozen source decisions](data/review.json)

The three batch files contain the original traces. During assembly, all 477 proposals passed the checks for simple polygons, in-frame vertices, interior taps and zero shared pixels with other proposals and existing reviewed outlines. The earlier duplicate holds were checked separately. The revision is allowed to occupy its flagged predecessor's footprint. Each selected proposal retains its batch number in the geometry register.

Image features and projected overlap identified 24 cross-view candidate pairs for visual comparison. Four drafts from the same foreground plant cluster in W97847385 were withheld in favour of W97847406. Their correspondence is uncertain. Shared subjects can still remain, especially along the irrigation line. Related views retain one group for future evaluation. Around 73% of the proposals, including the revision, belong to the same broad Philippine group. A larger number of traces has not increased the number of independent photographs. Fifteen masks have under 500 foreground pixels on the review grid. Inspect at high zoom before accepting.

## Baseline results

The [96-leaf checkpoint](runs/grouped96/decoder.safetensors) scored **48.52% mean IoU and 64.13% mean Dice** on 12 validation leaves. Every prediction contained the original tap. Boundary F1 was 16.53% at three pixels, and neighbouring accepted tissue accounted for 18.9% of predicted pixels. These are experimental results from three held-out groups. The [separate 108-leaf checkpoint](runs/full108/decoder.safetensors) uses all approved examples and has no independent validation result. Both require the shared Phase 1 encoder. See the [protocol and inference command](PROTOCOL.md).

## Workspace

| Directory | Purpose |
|---|---|
| [data](data/) | Frozen source export, accepted masks and split manifest |
| [annotations](annotations/) | Raw draws, working overlays, proposed correction and duplicate decisions |
| [guides](guides/) | Review references, cached image features and pair comparison sheets |
| [review](review/) | Generated offline HTML files, review JSON, coverage and geometry |
| [runs](runs/) | Fit rosters, loss histories, decoder weights and held-out predictions |
| [src](src/) | Training, inference, diagnostics, assembly and verification |

To reproduce the review from the frozen files, run the following from this directory. Keep exports separately. The assembly command regenerates the gallery and reports. The source photos and previous-phase scripts are read from their existing folders. Review and model files remain local.

```powershell
$python = "..\.venv\Scripts\python.exe"
& $python -B src/prior.py
& $python -B src/cross.py
& $python -B src/assemble.py
node src/test.cjs
node src/controls.cjs
```

The tests exercise JSON round trips, invalid imports, reference collisions, initial pending state and control logic. They use in-memory decisions. No human approval has been inferred from them.
