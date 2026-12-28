# Exploratory cross-validation on the existing screening photos

**Both verifiers failed the protection objective.** Each kept 115/420 healthy alerts and lost Rifat0332 in fold 3, leaving 451/474 blast alerts. Neither was deployed. These are within-sample results using labels from an already examined screen. No fresh held-out claim is justified.

The frozen A filtered model supplies 567 existing alerts. Train one photo-level verifier on the remaining blocks to determine which of the held-out alerts to suppress. Photos without an A alert are unchanged. The static features describe region geometry, neural support, local contrast and local edge evidence. The second model adds aligned horizontal reflection and 90° rotation support statistics for the same candidate. It has no additional independently labelled examples.

| Held-out block | Healthy alerts | Prior blast alerts | Neighbor or group alerts excluded from fitting | Healthy removed by either model | Prior blast removed by each |
|---|---:|---:|---:|---:|---:|
| 1 | 18 | 92 | 5 | 0 | 0 |
| 2 | 19 | 90 | 8 | 0 | 0 |
| 3 | 21 | 89 | 9 | 0 | 1 |
| 4 | 33 | 91 | 7 | 0 | 0 |
| 5 | 24 | 90 | 2 | 0 | 0 |

Positive vote cutoffs were 90% of the lowest nested out-of-fold positive vote, capped at .35. The static fold-3 cutoff was .15094 and Rifat0332 scored .13922. Its augmented cutoff was .12495 and the score .12021. The original alert had largest area 24, total raw area 54 and peak .98654. A train-fold safeguard did not protect the held-out photo. These particular results are conditional on this model, feature set and cutoff rule.

**Grouping limits.** Five contiguous blocks were formed by original number within each label. All transformed views stay with one photo. Training excludes any held-out similarity group and two adjacent ID ranks on each side within class, including nested calibration. Exact hashes and high orientation-invariant thumbnail correlation produced 881 groups across 894 photos, including 11 pairs and one triple. Visual similarity can group unrelated leaves or miss repeated views. Acquisition identity is not established. Identification fields control splitting and joining only. The 48 labelled mask pairs remain outside fitting. Existing model weights, release files and benchmark scores are unchanged.

[Fixed protocol](protocol.md) · Fold results (local) · Every held-out vote (local) · Groups and correlations (local) · Features (local)

Run [study.py](study.py) with the project Python environment after the screen and orientation maps are present. It reads only the current screening data and probability maps and regenerates the CSVs here.
