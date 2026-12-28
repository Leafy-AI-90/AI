# Independent release audit

**Keep A_filtered as the selected model.** Joint improved small matches and retained all earlier small, tiny and blast-photo IDs across both native controls. It failed the [locked decision rules](../Benchmark/protocol.md). Healthy alerts tied combined. At 512 it lost two larger combined matches, added unmatched components and splits, and fell below combined on pooled overlap and contour F1.

| Measure | A_filtered | Combined | Joint |
|---|---:|---:|---:|
| Blast-labelled flags | 451/474 | 451/474 | 451/474 |
| Healthy-labelled flags | 114/420 | 111/420 | 111/420 |
| Small at 128 | 27/116 | 34/116 | 39/116 |
| Tiny at 128 | 2/52 | 3/52 | 7/52 |
| Small at 512 | 23/133 | 26/133 | 33/133 |
| Tiny at 512 | 2/67 | 2/67 | 6/67 |
| Larger at 512 | 40/106 | 42/106 | 40/106 |
| Unmatched / splits / merges at 512 | 136 / 17 / 8 | 127 / 16 / 10 | 142 / 19 / 8 |
| IoU / contour F1 at 512 | 31.62% / 45.71% | 32.24% / 47.02% | 32.07% / 46.96% |

## What changed

- At 128 joint retained all matches and gained 13 over A and five over combined. At 512 it retained all A matches and gained ten. Relative to combined, it gained seven small matches and lost two larger ones. BLAST2_031.JPG #12 and PS76 #4 each split into two predictions. Their best IoUs dropped from .528 to .312 and .516 to .178. Both losses already appear at the instance-separation stage. Changes by stage (local)
- **The frozen tile and separation rules account for the small-match gain.** The [M removal check](../Fusion/Attribution/without_m.py) disables M proposals and its contribution to ranking. Removing M changed four pixels on three 128 masks, no pixels at 512, no matched IDs and no photo decisions. The four additional tiny matches from tiles at 128 all come from PS78. At 512 the five extra strict tile matches come from PS77 and PS78.
- **The previous forest accounts for all three healthy suppressions.** Healthy0058, Healthy0238 and Healthy0541 also disappear under combined. The added margin rule removed only one fit and one development alert beyond the forest, both Islam photos. On the Rifat screen, 79 healthy and 157 blast alerts had usable features after combined. Five healthy and four blast passed everything except the connected red-patch check. Removing it would lose four blast flags. The saved calibration checks use the column `margin` for a Boolean judgment, while the original features (local) contain the fraction. Independent replay reproduced each judgment. Gate counts in evaluation order (local) · Per-photo evidence (local)
- M_filtered by itself lost Rifat0035 and added Rifat0236 and Rifat0293. Its 452 blast flags hide the loss. It flagged 121 healthy photos. At epoch 12 M_filtered lost one earlier A blast flag and gained six, with 124 healthy flags. All ten methods flagged the same two of 23 reused external healthy photos. Photo checks (local)

## Training and evidence

[Verification](verify.py) checked all 12 checkpoint hashes, frozen fusion dependencies, exposure records, score calculations and selection. All 439 fit IDs occurred once in each epoch, with 5,268 distinct view hashes over 360 steps. The selected fourth epoch retained 1,756 exposures and 120 steps. Only a 9,500-parameter RGB residual network trained. The training replay (local) reports all 20 parameter tensors changed and all 5,268 views reproduced. The 11 development tiny targets went unmatched in every epoch.

Fit and development group IDs were disjoint. No exact files overlapped across the 439 fit, 68 development, 48 masked, 894 screen and 23 external photos. Repeated views of a plant remain possible. A previously trained on PS26 and PS41, which supply all 11 development tiny targets. B previously trained on these and the 36 held-out healthy images. Only M held them out of training. Development and repeated comparisons cannot certify performance on new plants.

All 894 native controls agree by ID with the previous decoder replay (local). The input log (local) records 700 recomputed screen photos, 194 identical carryovers and 48 identical benchmark originals. Full masks and the alert shortcut agreed on 48 pairs and six screen examples. The shortcut follows from the 128 alert safeguard and an M-independent veto. Photo flags do not prove localization.

Independent rescoring (local) checked all 28 model/grid series, including the terminal checkpoint, directly against archived labels. It verified every blast match ID, 8-connected splits and merges, unmatched counts, overlap, marked brown confusion and edge correspondence using Euclidean disk dilation. The sealed test stayed untouched. Reproduction uses the project's PostTraining Python environment and RicePilot imports, running `verify.py` and [margin_replay.py](margin_replay.py) from this folder.

