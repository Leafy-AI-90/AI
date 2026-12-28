# Separating neighboring lesions and adding native detail

**Joint retained every small and tiny match from both earlier controls.** It reached 39/116 small matches at 128 and 33/133 at 512. Relative to the union of earlier hits, the four new 128 matches came from PS78. The five new 512 matches came from PS77 and PS78. These are very few distinct source photos. Native unmatched predictions increased and healthy alerts tied the earlier combined system, so this candidate stays experimental.

[Benchmark protocol](../Benchmark/protocol.md) · [Paired measurements](../Benchmark/metrics.csv) · Retained identities (local) · Individual changes (local) · Fusion lock (local)

## Comparative results

All scores use the full native decoder, with orientation applied before resizing. The counts for the 894-photo screen differ from the earlier reduced-JPEG comparisons.

| Rule | Small 128 | Tiny 128 | Small 512 | Tiny 512 | Unmatched 512 | Splits 512 | Merges 512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_filtered | 27 | 2 | 23 | 2 | 136 | 17 | 8 |
| Earlier combined | 34 | 3 | 26 | 2 | 127 | 16 | 10 |
| Separate | 35 | 3 | 28 | 2 | 141 | 19 | 8 |
| Detail | 39 | 7 | 33 | 6 | 142 | 19 | 8 |
| Learned | 35 | 3 | 28 | 2 | 141 | 19 | 8 |
| Fusion or joint | 39 | 7 | 33 | 6 | 142 | 19 | 8 |

The development goal was to keep neighboring lesions separate while preserving small matches. Enforcing separation restored earlier small matches but also prevented some correct joins. At 512 two larger matches found by combined were lost, BLAST2_031.JPG region 12 and PS76 region 4. All matches from A_filtered survived. Native IoU was 32.07% and tolerance contour F1 was 46.96%, both below combined at 32.24% and 47.02%. No unmatched native singleton appeared.

Both the earlier combined method and joint flagged 451/474 blast-labelled photos and 111/420 healthy-labelled photos, preserving all prior native blast flags. A_filtered flagged 114 healthy-labelled photos. All three healthy-alert removals came from the earlier forest. The new leaf-margin rule contributed no extra removals on this screen. Independent alert replay (local)

### Did the new decoder cause the gains?

A separate [post-lock attribution test](Attribution/without_m.py) passed no learned M map into the frozen function. This disables M proposals and removes their influence from the support term used to rank tile proposals. It leaves A, context, B, geometry, color measurements, ordering rules and budgets unchanged. This test was requested after scoring and did not participate in model selection.

- All 48 native masks were pixel-identical without M. The selected tiled proposals also stayed identical at both grids. M may have changed their numerical order without changing which proposals survived.
- At 128, removing M removed four pixels in three photos, PS77, PS79 and RB11. Matched identities stayed the same, unmatched predictions fell from 121 to 119, and contour F1 changed from 53.00% to 52.94%.
- The screen replay (local) checked the 894 photo decisions against the locked joint outputs and found zero changes. The screen decision excludes M by design.
- On these samples the small-target improvements came from preventing prior joins and adding tiled A detections. No additional small matches were attributable to the learned decoder in the joint pipeline. This finding is specific to the frozen fusion rules.

Attribution metrics (local) · Per-image changes (local) · Screen replay (local) · Timing and summary (local)

## Inference steps

1. **Protect earlier instances.** Begin from A_filtered and the earlier [independent spatial rule](../../15_Boundaries/Independent/Spatial/spatial.py). In each proposed region connecting multiple prior components, initialize one marker per A component. Grow simultaneous eight-neighbor fronts inside the proposed region, rejecting disputed pixels and adjacent fronts that would connect. Preserve original small component shapes in conflicted regions. Reject large-region growth beyond 15%. This [separation rule](instances.py) cannot unmix lesions already connected in A.
2. **Check image detail.** Run [nine 512 tiles](tiles.py) on a 1024-square resampling only when an A_filtered alert exists and the decoded photo has at least 1024 pixels on each axis. Raised-cosine overlap weights blend adjacent tiles. Average 2×2 cells back to 512. The benchmark verifies the previous diagnostic cache before reuse. Live inference evaluates these tiles on demand. The same eligibility rule applies to both.
3. **Rank isolated additions.** [Proposal rules](proposals.py) screen 0.90 regions for size, separation, compactness, peak at least 0.95 and local color evidence. Tiled proposals require some A or context evidence, plus contrast with the surrounding tissue. M proposals require A support and either context or tiled support. No new region may touch an earlier prediction. Keep at most four proposals per alert at 128 and three at 512, including at most one proposed by M. The detail mode uses M as one ranking input. The learned mode can use tile corroboration. The separate attribution test above removes M completely.
4. **Protect screening decisions.** Restore the previous 128 mask if a spatial change would alter the presence of an eight-pixel connected alert. Apply the [earlier forest](../../15_Boundaries/Independent/Healthy/veto.py) and a [margin check](margin.py) on the original A response. The added veto requires limited area and peak, low forest support, overlap with bright neutral background, proximity to its margin, nearby green tissue, little red pigmentation and insufficient local context support. It clears both grids together. The margin is inferred from RGB, without leaf-outline ground truth.

[Public function](fusion.py) returns six binary masks. Separate applies instance protection, detail adds tiled proposals, learned adds M proposals, fusion pools both, margin applies both vetoes to A_filtered, and joint applies both vetoes to fusion. The fast screen path calls the identical veto and avoids B, M and all tiling. It returns the same flags by construction. Additional pixel-level predictions are needed for masks and lesion localization.

## Calibration and limits

The current split (local) uses 439 fitting and 68 development photos. Earlier frozen models have already seen some of these images. In particular, PS26 and PS41 are development cases for M but appeared in A fitting, and 36 development healthy originals were in B's training pool. Prior model exposure prevents treating development checks as independent validation. No comparative masks, screen or external labels were used to choose the new rules.

- Native-detail trials (local) found only four fully annotated and fourteen partially approved fitting photos with enough resolution for 2× crops. The 162 training tiles and accompanying full-frame inputs took about 40 seconds on three CPU threads. Only marked overlaps were considered on partial photos. Candidate measurements (local) and ranked trials (local) include unsuccessful proposals. Sparse caps of four and three were the first tested budgets retaining a strict additional match on dense training photos at 128 and 512 respectively. These are local overlaps, before full image-level gating and one-to-one assignment.
- Among 227 raw A alerts in training and development (local), 161 fitting and 15 development positive alerts survived. On healthy-labelled fitting images, 13 survived A_filtered, 10 survived the forest and nine survived the new gate. On development, the same counts were four, three and two. The incremental rejections were both from Islam. Transfer to the comparison screen was weak.
- Development checks (local) paired the locked M probabilities with the 15 blast masks. All prior matched identities survived both grids. The other development images contributed to flag checks (local). No positive development photo was eligible for the native tiling condition. [Synthetic tests](tests.py) cover shape conflicts, adjacent growth, separated additions, pure negatives and alert equivalence. Live checks (local) matched four on-disk PowerShell predictions to cached training replay on two high-resolution training photos. Rifat0001 triggered tiling and Rifat0219 was clear.

## Run

From the Leafy AI root, choose an existing input and an unused PNG output. The [launcher](../Training/predict.ps1) reads native RGB with EXIF orientation.

```powershell
.\Outputs\17_Multiscale\Training\predict.ps1 -Mode joint -Image ".\leaf.jpg" -Output ".\joint.png" -Grid 512
```

For a fresh reproduction use the existing Python environment and the project archives, checkpoints and caches. Work in a separate project copy and preserve the original frozen records. After training data preparation, run samples.py, tile_training.py, check_detail.py, check_margin.py, calibrate.py and tests.py. After the M lock, run audit.py and freeze.py. The saved timing files depend on the machine. The scripts require RicePilot/Training and its .deps directory on PYTHONPATH. For the attribution script include Outputs/06_Code as well and first complete the independent benchmark.
