# Shanghai bok choy | Phase 1 scorecard

[Open the offline validation viewer](Validation.html) · [Dataset audit](../audit/README.md) · [Reproduction guide](../PROTOCOL.md)

## Published split

Each entry gives a pooled pixel estimate followed by a 95% bootstrap interval for that seed. The mean and range describe three runs, with no checkpoint selection. The foreground combines all labelled plants in each photograph.

| Seed | IoU | Dice | Precision | Recall |
|---:|---:|---:|---:|---:|
| 0 | 92.18% (90.18%–93.96%) | 95.93% (94.84%–96.89%) | 95.86% (93.88%–97.56%) | 95.99% (95.34%–96.61%) |
| 1 | 91.33% (89.27%–93.21%) | 95.47% (94.33%–96.49%) | 96.14% (94.20%–97.79%) | 94.81% (93.88%–95.69%) |
| 2 | 92.07% (90.04%–93.88%) | 95.87% (94.76%–96.85%) | 95.93% (93.97%–97.62%) | 95.81% (95.08%–96.49%) |
| Mean | 91.86% | 95.76% | 95.98% | 95.54% |
| Range | 91.33%–92.18% | 95.47%–95.93% | 95.86%–96.14% | 94.81%–95.99% |

All 115 original validation photos. Each interval resamples photos 10,000 times. Possible repeated plants make these intervals conditional on the available photographs.

## Check for overlap with training

| Seed | IoU | Dice | Precision | Recall |
|---:|---:|---:|---:|---:|
| 0 | 92.10% (89.84%–94.10%) | 95.89% (94.65%–96.96%) | 95.79% (93.59%–97.65%) | 95.99% (95.25%–96.64%) |
| 1 | 91.35% (88.98%–93.45%) | 95.48% (94.17%–96.61%) | 96.04% (93.90%–97.86%) | 94.92% (93.92%–95.85%) |
| 2 | 92.01% (89.74%–94.06%) | 95.84% (94.59%–96.94%) | 95.81% (93.63%–97.68%) | 95.87% (95.08%–96.57%) |
| Mean | 91.82% | 95.74% | 95.88% | 95.60% |
| Range | 91.35%–92.10% | 95.48%–95.89% | 95.79%–96.04% | 94.92%–95.99% |

The same predictions were rescored on 100 retained photographs. The check removes 15 validation photos linked to training photos by the foreground screen. Intervals resample the 97 retained groups 10,000 times. The screen can miss repeated views or join different plants.

## Performance by scene

Groups can overlap. The frame-edge flag comes from the reference polygons. Some cropped plants are unlabelled. A photo with one labelled plant can still show other foliage.

| Group | Photos | Seed 0 IoU | Seed 1 IoU | Seed 2 IoU |
|---|---:|---:|---:|---:|
| All | 115 | 92.18% | 91.33% | 92.07% |
| One plant | 77 | 94.25% | 93.86% | 94.16% |
| Outline at frame edge | 17 | 87.76% | 86.20% | 87.53% |
| No outline at frame edge | 98 | 93.68% | 93.08% | 93.62% |
| Flagged overlap | 15 | 92.76% | 91.16% | 92.49% |
| Screened remainder | 100 | 92.10% | 91.35% | 92.01% |
| Multiple plants | 38 | 90.19% | 88.92% | 90.07% |

## Lowest mean overlap

Sorted by mean per-photo IoU across all three seeds. The viewer supports searching by photo ID.

| Photo | Labelled plants | Seed 0 | Seed 1 | Seed 2 | Possible training overlap |
|---|---:|---:|---:|---:|---|
| hik_0567 | 1 | 49.51% | 44.73% | 48.32% | No |
| hik_0546 | 1 | 69.09% | 54.22% | 53.07% | No |
| hik_0569 | 3 | 69.35% | 63.70% | 69.53% | No |
| hik_0550 | 3 | 68.64% | 69.22% | 69.14% | No |
| hik_0574 | 4 | 76.92% | 76.75% | 76.98% | No |
| hik_0549 | 3 | 78.05% | 75.80% | 77.13% | No |
| hik_0545 | 1 | 74.98% | 76.56% | 81.84% | No |
| hik_0542 | 4 | 78.94% | 78.43% | 77.09% | No |
| hik_0575 | 1 | 78.29% | 82.30% | 81.65% | Yes |
| hik_0564 | 2 | 83.64% | 82.87% | 84.81% | Yes |

## Interpretation

The masks measure agreement with supplied whole-plant annotations at 256 × 256. This experiment cannot evaluate selection of an individual choy sum leaf, user taps, physical area, nutrient levels or generalisation to camera phones.

[Primary estimates](metrics.csv) · [Sensitivity estimates](sensitivity.csv) · [Per-photo counts](per_photo.csv) · [Subgroups](subgroups.csv) · [Replay record](verification.json)
