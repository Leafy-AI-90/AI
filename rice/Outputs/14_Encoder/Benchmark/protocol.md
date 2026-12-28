# Encoder comparison protocol

The sole primary is FT_dual. A_filtered is the incumbent. Choose each continuation checkpoint only from the development score supplied by training, breaking ties with the earliest epoch. That score uses foreground IoU minus 0.5 times brown overlap, plus 0.15 times strict small-target recall, minus 0.2 times the fraction of prior blast photo alerts lost and 0.1 times the fraction of previously matched small targets lost. No tuning of weights, thresholds or policies on scored photographs.

## Endpoints

- Strict goal requires fewer than 115 alerts among 420 healthy-labelled photos, retention of all 452 previously flagged blast-labelled photos among 474, and a strict gain above 27/116 and 23/133 small targets. All previously matched small and tiny target IDs must remain.
- A partial improvement must retain every previous blast alert and every small and tiny match, never increase healthy alerts and improve at least one of healthy alerts or the small counts.
- Adoption requires the strict goal plus at most 136 unmatched native regions and zero unmatched native singletons. Report these two fragmentation checks separately. Retain A_filtered unless the primary passes. All secondary results remain diagnostic.
- Flags use at least eight connected positive pixels at 128. Mask scoring uses the same 30 blast and 18 brown-spot mask pairs at both grids. Use eight-connected regions and maximum summed IoU assignment, then a minimum 0.50 IoU. Small means under 32 pixels at 128 or under 512 at 512. Tiny means at most four or 64 pixels respectively. Use a 0.90 probability cutoff.

## Prespecified policies

Apply the same rules to FT and the matched decoder-only control. Raw thresholds the student. Filtered substitutes the student for the former 512 network in the existing fixed pipeline. Suppress vetoes a frame if the student lacks an alert and local 0.90 support within two pixels of the previous filtered prediction, and either frozen context lacks local 0.85 support or the previous chroma rule detects a rim, green or streak cue. Recover adds isolated small filtered student components only on a previous alert frame. Keep areas 1 through 31 on the legacy grid or 8 through 511 at native size, away from prior regions by a one-legacy-pixel dilation and with peak A support at least 0.70. Dual combines suppression and recovery only on retained frames. All frame tests run on the 128 grid.

Use the 23 independent-source healthy representatives after selection. This is a reused comparison and cannot represent a fresh blind external test. Keep the sealed 22 excluded. Do not use any evaluation subset for learning.

