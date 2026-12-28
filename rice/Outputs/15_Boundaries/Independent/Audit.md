# Independent follow-up audit

**Suppression alone reduced healthy-labelled flags from 115 to 113 of 420.** It retained all 452 prior blast flags and reproduced every A_filtered mask pixel on both grids. The two removed alerts (local) were Healthy0058 and Healthy0238. Their maximum region votes were 0.33658 and 0.24378 against a 0.35 cutoff. The difference is 0.48 percentage points on a reused screen.

**Combining the rules improved the totals but lost previous matches.** The combined masks exactly equalled the spatial masks on all 48 pairs at each resolution. At 128, small matches rose from 27 to 34 with eight gains and one loss. At 512 they rose from 23 to 26 with five gains and two losses. Every previous tiny and larger match survived. Each loss coincided with a new merge (local). RB13 regions 6 and 7 merged at both grids, losing region 7. BLAST2_031.JPG regions 1 and 3 merged at 512, losing region 3.

Native unmatched regions fell from 136 to 127. Three previous splits resolved and two new splits appeared, reducing split targets from 17 to 16. Merged predictions rose from eight to ten. Contour F1 improved from 52.31% to 53.03% at 128 and 45.71% to 47.02% at 512. Exact edge F1 and mask IoU also rose on both grids. Per-grid results (local)

The [read-only replay](audit_followup.py) verified module hashes, 384 masks against archive annotations, all 3,576 screen rows and 92 external records. It recomputed forest decisions from original RGB and A maps on all 154 eligible prior alerts, including 90 blast-labelled and 64 healthy-labelled photos. No external alerts occurred. The development set had no eligible blast alerts. This limits evidence for transfer. The completed checks confirm the saved results, without certifying what individual authors knew before locking.

Neither the complete release criteria nor the segmentation-only criteria were met. The primary decision (local) and original metrics remain unchanged.

