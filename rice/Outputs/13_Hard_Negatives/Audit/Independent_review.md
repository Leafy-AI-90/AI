# Independent release audit

**Keep A_filtered.** HN_verify (local), the predeclared primary, reproduced every prior photo flag and every pixel of all 48 evaluation masks at both grids. It retained both tiny matches per grid, 136 unmatched 512 components and zero unmatched singleton pixels. Its 115 healthy alerts failed the required strict reduction. The release decision (local) and [protocol](../Benchmark/protocol.md) match the hashes in release_check.json (local).

## Detection accounting

Each cell gives the count followed by **prior identities lost / new identities gained** relative to A_filtered. The 128 and 512 columns count matched small target components separately. A new hit never cancels a prior loss.

| Configuration | Healthy of 420 | Blast of 474 | Small of 116 at 128 | Small of 133 at 512 |
|---|---:|---:|---:|---:|
| A_filtered | 115 | 452 | 27 | 23 |
| HN_verify | 115 (0/0) | 452 (0/0) | 27 (0/0) | 23 (0/0) |
| HN_filtered | 96 (19/0) | 445 (7/0) | 23 (4/0) | 19 (5/1) |
| HN_context | 108 (7/0) | 446 (6/0) | 27 (0/0) | 23 (0/0) |
| control_filtered | 118 (0/3) | 454 (0/2) | 27 (2/2) | 23 (0/0) |
| HN8_filtered | 83 (32/0) | 435 (17/0) | 26 (1/0) | 22 (2/1) |
| control8_filtered | 118 (0/3) | 454 (0/2) | 27 (2/2) | 23 (0/0) |

Recomputed all 23 current configurations (local) from saved predictions. Checked each of the 894 photo IDs, labels and eight-pixel flags against recorded component sizes and historical flags. Independently rescored the saved masks against the source archive using eight-connected components, maximum summed IoU assignment and IoU ≥ 0.50. Reconciled each small identity, tiny counts, pooled blast IoU and unmatched counts. No configuration passed. See photo changes (local) and lesion changes (local).

The final comparison (local) preserves all 81 historical rows, including the two rescored baselines, and adds 21 configurations. The 43 early rows with missing paired fields all fail at least one necessary aggregate count. Missing fields give no evidence of zero losses. The separate 23 external representatives (local) gave zero alerts for every current configuration. Both screens use provisional source labels. The reused evaluation sets cannot establish performance on new plants.

## Training and split checks

- Reconciled training (local) with 140 original fit photos, 24 added PlantSeg training photos, 95 approvals and 132 healthy-labelled photos. All 1,481 SHA-256 values were distinct across training, 30 development, 48 segmentation, 894 screen, 86 external healthy, ten quarantined and 22 sealed entries. Used metadata only for sealed entries. Inherited fit groups were disjoint from the other inherited splits. Exact file separation cannot rule out related views.
- Replayed [log_check.py](log_check.py) from the Audit directory for both runs (local). Their ordered exposure logs were identical, with 391 images per epoch, eight epochs and 264 updates per run. Compared all 16 snapshot hashes, verified every encoder tensor against A and confirmed decoder changes. Recomputed development scores from logged metrics. The earliest maxima selected HN epoch 1 (0.513366) and control epoch 7 (0.522804). Epoch 8 comparisons control for training duration and serve only as diagnostics.
- [Mining](../Training/mine.py) ranks the top 1% within each eligible negative area by mean teacher and detached student probability. The 225 records per epoch cover 350,764 pixel selections. The compact logs record peak coordinates only. Equal component weighting and one-sided retention on confident marked positives encourage preservation. Raw HN lost one of 57 previously touched development regions every epoch. Development touches use any overlap and differ from the strict benchmark matches.

