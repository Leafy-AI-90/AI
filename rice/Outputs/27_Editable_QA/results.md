# Editable outline verification

The final `Leafy_Annotation_Editor_v2.zip` passed the simulated interaction and archive checks on 26 December 2026. The tested ZIP contains 22,604,711 bytes.

| Artifact | SHA-256 |
| --- | --- |
| ZIP | `9bf9e09e609312dfedc9095a3a467f7a35c815e8c94d841e0da73e2f5b02be45` |
| Local v2 Review.html | `c4817a62206b65946d18ec0169d0977b4ee551957948bc1e8ed3f45229b9991c` |

| Check | Result |
| --- | --- |
| Archive | ZIP integrity passed. Only Review.html and START_HERE.txt were present. The files matched the local package after normalizing line endings. The path scan found no local user paths. The page used embedded images and a restrictive content policy. |
| Source data | All 107 cases matched the v1 drafts, including 92 regions, 15 blast photos, 133 polygons and 111 alerts. All 85 distinct image hashes matched the originals. Pillow decoded 71 JPEGs and 14 PNGs and checked their dimensions after EXIF orientation. |
| Navigation | Verified zoom, refit, mark selection, layer visibility and alert geometry. The first build numbered the first mark P02. The corrected package passed label and detail title checks on all 133 marks. |
| Geometry | Exercised zoom, full-photo centering and pan before dragging an original vertex to (820.80, 451.32). Inserted a point at (818, 428), removed it, then undid the removal. Checked save, decision reset, undo, cancellation, restore, deletion of one mark and deletion of the last mark. |
| Drawing | Added two shapes to a blank 3472-pixel image. Checked closure by button and by clicking the start point, incomplete outlines, repeated points, crossed edges, canceled drawing and interrupted drags. |
| Partial work | Three simulated decisions, four edited cases, Unicode notes, a note on a pending case, and an independent alert rating survived reload. The remaining 104 cases stayed pending. The local v2 page imported the portable download and preserved exact full-resolution geometry. A new portable session reopened the return download after a local edit. |
| Full queue | Added a synthetic triangle and accepted the result in each of 107 cases inside a separate test session. Imported that JSON into local v2 and reloaded. Both canvases reproduced all 240 expected polygon paths exactly. |
| Recovery | Both pages imported v1 JSON with decisions, notes and alert ratings intact. Each rejected 22 malformed files without changing existing answers or stored work. A declined replacement preserved local work. Incorrect image dimensions disabled editing and decisions. Blocked storage still permitted export. |

Run `python -B check.py` from this folder with Python, Pillow and Node.js installed. The default input is the ZIP in Downloads. An optional first argument selects another trusted build of the same package.

The harness runs the actual inline scripts in a Node VM. It simulates browser APIs and inspects the resulting canvas paths, local storage and downloaded JSON. It does not verify rendering, browser-specific storage behavior or operating system dialogs. Synthetic reviews and downloads existed only in memory. The tests used no browser profiles and changed no annotations, images or training data.
