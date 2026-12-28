# Independent multileaf audit

**The two verifiers fail blast retention.** Both removed the same held healthy alert, Z089. The additional multileaf training images gave no further held benefit. All 17 held blast pictures bypassed both verifiers.

| Label and cohort | Native A | Joint with prior veto | Control | Multi |
|---|---:|---:|---:|---:|
| Rifat healthy / 420 | 114 | 108 | 97 | 96 |
| Rifat blast / 474 | 451 | 451 | 440 | 439 |
| Held healthy / 11 | 3 | 3 | 2 | 2 |
| Held blast / 17 | 17 | 17 | 17 | 17 |

The control lost 11 blast alerts and removed 11 healthy alerts relative to joint. Multi lost 12 and removed 12, with zero gains in either class. **Only two decisions differed between arms.** Healthy0154 scored 0.39564 under control and 0.24395 under multi. Rifat0109 scored 0.34741 and 0.24342. Both multi scores fell just below the locked 0.25 cutoff. These photo labels supply no lesion locations.

## What the safeguards covered

[Independent replay](guards.py) reproduced the 970 photo decisions from prior flags, probability maps and locked verifier scores. Each image and reason (local) records both cutoff scores when eligible. The 894 prior screen controls also matched archived IDs, labels and alerts.

- Of 451 positive blast screen photos, 35 could be vetoed. Of 108 healthy alerts, 29 could be vetoed. Multi removed 12 in each set.
- Only one of 28 held frames was eligible. Z101 and Z102, both in the same dense group, retained alerts. Of the 17 blast photos, 13 were protected by area and four by warmth. The development check (local) found zero eligible blast photos out of 15. The selection metric measures patch loss and offers little evidence about protecting weak blast alerts.
- Across the 48 paired images, no alert was eligible. Both grids matched the previous joint masks pixel for pixel. Rescoring (local) verified all 14 model-grid series against source masks, including individual target IDs. Both arms kept 39/116 small matches at 128 and 33/133 at 512. Neither verifier contributed a localization gain.

## Data and training

[Independent checks](verify.py) verified the 43 selected originals against the ZIP, file and RGB hashes, 25 disjoint visual groups, previous protected hashes and both earlier review lists. The 26 healthy photos were in the previous withheld archive pool. None belonged to the 402 rejected gallery photos. The maximum centered grayscale correlation at 40 × 40 across eight orientations was 0.720 rounded up against the 402 and 0.568 rounded up for training against held frames. [Preparation evidence](../Data/README.md) includes a broader prior-source comparison. No checked duplication emerged. Missing plant IDs, earlier metadata-only records and possible shifted views limit that conclusion. Held scenes share a source with training.

Both verifiers selected epoch 16 by the specified weighted development loss. All 32 checkpoint hashes and logged exposures were checked. Each arm used 7,024 shared photo slots, 240 supplemental slots and 240 optimizer steps. Control repeated 141 distinct earlier healthy photos across those slots. Multi used 15 new healthy photos from 12 groups, each 16 times. All 45 new patch centers were reconstructed and used. Each slot sampled two centers. Eleven new photos had raw A peaks of at least 0.90. Only the downstream verifiers trained. Each new photo carried a source-level healthy label without a lesion mask or individual user decision.

The scripts read frozen project files and write audit CSVs here. Run guards.py and verify.py using the project PostTraining environment. No fitting, threshold changes or deployment occurred in this audit.
