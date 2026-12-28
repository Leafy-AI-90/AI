# Teammate archive verification

Passed on 26 December 2026 for `Leafy_Annotation_Review.zip` (22,600,761 bytes).

SHA-256 `ec152505f6a5d030794c0e41f74fc6b82ed78c4926ccd0af746a7d23385d4626`

| Check | Result |
| --- | --- |
| Archive | ZIP integrity passed. Only `START_HERE.txt` and `Review.html` were present. A scan of the guide, page and decoded images found no local user paths. |
| Relocation | The test copied the HTML alone into a new directory with spaces in its name, renamed the file and ran its inline script. All 107 cases opened from embedded images. |
| Photos | Pillow decoded 71 JPEG and 14 PNG images. All 85 distinct images matched the original SHA-256 values, embedded MIME types and dimensions after EXIF orientation. Mismatched dimensions disabled decisions. |
| Drafts | Both versions started with identical data and empty answers. Zoom, refit and independent overlays passed for 133 draft polygons and 111 old alerts. |
| Reload | Two simulated verdicts, notes on both tabs, a note on a pending case and one old alert rating survived reload. Progress showed 1 of 92 regions, 1 of 15 blast photos and 2 of 107 total. The other 105 cases remained pending. |
| Transfer | The original review imported the portable page’s JSON download. After an additional simulated decision, its own download restored successfully in a fresh portable session. Both versions preserved all fields on reload and rejected a changed dataset, image hash, polygon coordinate or missing case without overwriting state. |
| Storage | The two pages used separate keys in a shared test store. Blocked reads and writes showed a warning alongside the export reminder. JSON export still worked. |

Run `python -B check.py` from this folder with Python, Pillow and Node.js available. The default input is the ZIP in Downloads. An optional first argument specifies a different path to the trusted local build.

The Node VM ran the actual page handlers against simulated DOM, canvas, image load, storage and download APIs. Browser rendering, OS dialogs and browser-specific file storage behavior remain untested. Decisions and downloads existed only in memory. The tests made no changes to the project review or training data.
