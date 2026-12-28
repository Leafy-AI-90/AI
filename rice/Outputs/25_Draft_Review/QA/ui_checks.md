# Offline review checks

**Passed on 26 December 2026.** All 92 region cases, 15 Blast photos and 19 optional Blast alert assessments start pending. Test decisions and backup downloads existed only in memory. No approvals, training runs or edits to earlier queues occurred.

| Check | Result |
|---|---|
| Source integrity | The generated review (local) matched a fresh in-memory build. The 107 case IDs, source paths, original image digests, 111 alert mask digests and draft contents matched the inputs. |
| Navigation | Both queues, 107 direct links, all CSV case links and the 15 Blast closeups resolved. Previous, next, pending, auto-advance, repeated-click protection, undo and completion passed. |
| Display geometry | Cyan paths matched all 133 polygons. Orange paths matched the original alert edges. The controls hid each layer independently. Every selected mark and alert fit the detail view, including three drafts extending beyond the old crop and one touching its lower boundary. Zoom and refit passed. |
| Decisions | Each verdict mapped correctly. The 11 cases without outlines could not accept a boundary. Blast alert choices stayed separate from the photo decision. Notes persisted across tabs, reload and undo. Incorrect image dimensions blocked verdicts. |
| Backup | The downloaded JSON round-tripped with both queues, IDs, hashes, coordinates, notes and verdicts intact. Cancelling a replacement preserved local choices. Thirteen invalid backup variants were rejected without overwriting the existing answers, including an array in place of a single alert verdict. Blocked storage displayed an export warning. |

## Reproduce

From `Outputs/25_Draft_Review`, use Python with Pillow and Node.js with built-in modules.

```sh
python -B build_review.py --check
node QA/test_ui.cjs
```

The [test harness](test_ui.cjs) runs the page script in a Node VM with simulated DOM elements, canvas calls, image loads, storage and downloads. It checks drawing coordinates and state transitions. Browser layout, OS file dialogs and persistence under a real browser profile remain untested. These checks establish no biological diagnosis or annotation quality rating.

