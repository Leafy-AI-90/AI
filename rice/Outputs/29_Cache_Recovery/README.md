# CPU cache recovery

Latest readback (local) · File-level SHA-256 checks (local) · [Missing-file audit](../28_Accuracy_Audit/README.md)

**All 801 files passed final readback.** The 76 files with historical SHA-256 records matched byte for byte. The other 725 passed replay checks and have new integrity records. Total logical size is 17,006,553,325 bytes.

All computations use the existing project interpreter, locked local weights, original CPU inference code and archived source images. No optimizer runs. No historical manifest, threshold, split, checkpoint or scoring file is replaced. The original volume had 221 GiB available before recovery.

| Artifacts | Count | Verification |
|---|---:|---|
| Rounds 12–17 probability maps | 48 | Original per-file SHA-256, ordered IDs and model hashes |
| Round 20 held-out predictions | 28 | Original per-file SHA-256, decoded RGB hash and three recorded control decisions |
| Round 17 training examples | 507 | Original image hashes, teacher alignment, masks, roster, 439 fit and 68 development assignments |
| Round 13 and 15 training tensors | 21 | Original source rosters, teacher checkpoint and metadata, finite arrays |
| Round 17 development array | 1 | All teacher and selected checkpoint metrics for 68 images |
| Round 10 control arrays | 4 | 192 benchmark masks plus area, largest component and alert for 1,788 model–photo combinations |
| Round 10 development and updated checkpoint arrays | 5 | Ordered IDs, original locks, replay of development and benchmark tables, screen rows and both mask grids |
| Round 21 Tiny | 137 | Locked development summary and individual scoring rows |
| Round 21 Tile | 50 | Locked per-image diagnostics and integration check, excluding measured runtime |

Only the first two rows have pre-existing file digests. For the other rows, the inventory records new digests for future integrity checks. Replaying the round 17 training inputs also reproduced the image hashes and metadata for all 5,268 saved training views. The original round 10 controls had no recorded probability digests. The regenerated controls use the full round 15 probabilities and the original bilinear projection.

The logs retain an initial checksum failure on the round 17 M benchmark. That three-thread attempt stayed in staging. The original scoring runner sets four CPU threads when importing its inference dependencies. Replaying with the original runner recovered both M maps with exact historical hashes. The final verification ran after this correction.

## Recheck from the project root

```powershell
.\PostTraining\.venv\Scripts\python.exe -B Outputs\29_Cache_Recovery\verify.py --all
```

The full verifier checks 609 original recovery paths and 192 additional intermediates. It returns an error on any mismatch or missing result. The optional `--progress` flag tolerates missing paths during an active run. The inventory covers the audited items and their supporting controls. Other experimental intermediates remain outside this inventory.

## Resume an interrupted run

Run once after prior recovery workers have stopped. This utility uses up to 12 CPU threads across three jobs and checks available physical memory before adding concurrent jobs.

```powershell
.\PostTraining\.venv\Scripts\python.exe -B -u Outputs\29_Cache_Recovery\resume.py
```

The workers write into `staged` first. They create missing legacy paths with NTFS hard links only after checks pass. A hard link and its staged source share the same bytes. Treat both as immutable. Existing files that disagree with a checksum cause an error. The scripts never accept the old round 17 verification marker as evidence that a map is present.

The JSON Lines logs under this directory record individual worker progress. The inventory and status are snapshots at the indicated local time.
