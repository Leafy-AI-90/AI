# Round 2 | Rice blast segmentation

**Selected pilot configuration — guard_control.** On 420 healthy-labelled photos, alerts fell from 136 to 123. On 474 blast-labelled photos, flags changed from 456 to 452. The same 27 small matches survived on the legacy grid. At full resolution, all 20 earlier matches survived and three were gained. Unmatched components fell from 1,140 to 136.

[Audit](Audit/README.md) · Full comparison (local) · Paired changes (local) · 116 targets (local) · Four largest reductions in component count (local)

## What changed

Two additional training epochs used 259 photos per pass. The 95 reviewed examples contain 137 marked regions. They join 71 existing blast masks and 93 competing brown-spot photos. The 23 updated outlines replaced earlier labels. Three text approvals were confirmed. Two corrected clear patches remove overlap with new spots. No annotation under review was used. The 30 development photos selected epoch two at a fixed 0.90 cutoff. The original split and reserved test remained intact.

The updated network alone matched 26/116 on the original grid. It lost PS81 region 5. It also matched only 19/133 at 512. This fails the preservation requirement. The recommended two-model pipeline keeps the previous 512 geometry and uses the earlier 256 network for whole-image context. A photo passes the check if its 256 model peaks at 0.50 or higher on the legacy grid, or its 512 model reaches 0.99 on the output grid. Full resolution uses a one-pixel closing and removes isolated components under eight pixels. At 128, only low-confidence one-pixel components are removed by the size rule. The 128 photo screen uses the same projection and rules as the 128 segmentation comparison.

The old-filter control isolates the filtering effect. The verified pipeline and the same filter without new weight verification differed on 0 mask pixels at 128, 0 at 512 and 0 image alerts. The measured benefit of the combined system must not be attributed to fine-tuning alone.

A further paired substitution test (local) ran the guard rule with the earlier 512 serving both roles. It reproduced the same masks for all 48 cases on both grids and the same 452 blast flags, with 123 healthy flags instead of 125. This simpler control became the default after reviewing the results. It was an additional exploratory analysis outside the original candidate list. The stricter previous + filter option keeps the 27 small matches and cuts healthy flags to 64 but loses 70 blast flags. It is available with -Variant old_filter.

## Results on common inputs

Asterisk marks the selected configuration. All counts use unchanged photo IDs. IoU is pooled over 30 blast-labelled photos at 128. Smaller healthy and unmatched counts are better. The last two columns show unmatched components and those comprising one pixel at full resolution.

| Configuration | Small /116 | Small /133 at 512 | Healthy /420 | Blast /474 | IoU | Unmatched at 512 | Singletons |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Selected two-model guard** * | 27 | 23 | 123 | 452 | 30.79% | 136 | 0 |
| B0 initial | 6 | 7 | 97 | 370 | 25.00% | 113 | 15 |
| B0 expanded | 8 | 6 | 103 | 397 | 29.29% | 256 | 50 |
| Decoder only | 11 | 7 | 141 | 431 | 29.96% | 264 | 55 |
| Encoder + decoder | 7 | 8 | 83 | 402 | 32.50% | 221 | 55 |
| 80 partial masks | 9 | 7 | 81 | 422 | 28.57% | 224 | 64 |
| 95 partial masks | 9 | 9 | 71 | 400 | 29.95% | 210 | 55 |
| Reviewed 256 | 8 | 10 | 54 | 363 | 30.18% | 215 | 56 |
| Previous 512 | 27 | 20 | 136 | 456 | 30.80% | 1140 | 932 |
| MobileNet generic | 12 | 11 | 128 | 370 | 47.72% | 188 | 17 |
| Round 2 raw | 26 | 19 | 138 | 455 | 30.23% | 1123 | 924 |
| Round 2 cleaned | 26 | 23 | 138 | 455 | 30.22% | 142 | 0 |
| Context check | 26 | 23 | 65 | 386 | 29.91% | 141 | 0 |
| Mean of two 512s | 26 | 23 | 65 | 386 | 30.18% | 140 | 0 |
| Verified regions | 27 | 23 | 64 | 386 | 30.41% | 135 | 0 |
| Guard with new weights | 27 | 23 | 125 | 452 | 30.79% | 136 | 0 |
| Previous + filter | 27 | 23 | 64 | 386 | 30.41% | 135 | 0 |

The generic MobileNet Pyramid also targeted brown spot and is contextual only. Earlier internal trials (local) and other generic decoder results (local) use the historical metrics available. [Historical reproduction](History/README.md) documents coverage.

## Tradeoffs and evidence

The selected system lost 4 previously flagged blast-labelled photos and gained 0. It cleared 13 earlier healthy flags and introduced 0. Some false alarms remain. Only 2 of 52 tiny references were matched on the original grid. Reducing fragmentation can also suppress real microscopic marks or join adjacent ones. No physical size is calibrated.

The 116 small references come from 14 photographs. An IoU of at least 0.50 is needed after one-to-one matching. Resampling the references changes their count to 133 on the full grid. Compare only within a grid. Unmatched predictions include fragments of real marks as well as errors. The same-collection photo screen defines a flag as an eight-connected region of at least eight pixels on the 128 grid. It does not establish correct localization or clinical or field diagnostic performance. The comparison is exploratory because the same benchmark has been reused to choose among candidates. No independent test was opened.

## Reproduction

[Frozen comparison protocol](Calibration/Protocol.md) · [Training source](Training/continual.py) · Checkpoint (local) · Selected dependencies (local) · Region decisions (local) · Full scores (local)

Run the local command from the Leafy AI project folder with an input photo and a new output path. Choose 512 for a native segmentation map or 128 for the legacy alert grid. The runner loads all required weights. White pixels denote candidate symptom areas.

```powershell
.\Outputs\10_Round2\Code\predict.ps1 -Image .\leaf.jpg -Output .\marks.png -Grid 512
```

The selected configuration uses the two earlier reviewed 512 and 256 checkpoints. Run -Variant guard to compare the three-model variant. The training checkpoint alone runs with -Variant update. Existing models are unchanged. Code/merge.py rebuilds the approval manifest from the frozen decisions and project files. Code/policy.py defines each option. Prediction maps are cached locally in Maps. Code/score.py and Code/compare.py use these to generate the same-grid scores. Code/control.py performs the two-model substitution check.
