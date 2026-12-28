# Exploratory scene routing

The scene rule selected 28 of 970 photos, but none passed all the checks needed for the learned verifier to run. Both routed arms exactly reproduced joint_veto. Routing lost the improvement on Z089 (local). Keep the existing default.

This test was requested after the primary paired results were available. It cannot serve as independent validation. The original [comparison](../../README.md) and inference defaults remain unchanged.

## What the route would do

For each full native RGB photo, compute the [fixed scene rule](../../Routing/route.py). It checks for separate green blades on a pale background or repeated directional edges across green foliage. [Rule and limitations](../../Routing/README.md). Start with the existing joint_veto alert and masks. When the rule returns false, keep that result. When it returns true, apply the corresponding verifier exactly as tested previously. The static protection rules still operate. A photo is eligible only if routing is active, the prior method flagged it and the protection rules permit a learned decision. A score below the fixed cutoff clears the alert and masks. The router cannot add new detections.

The benchmark reused the exact control and multileaf results. It applies the scene test to all rows, including images the earlier detector had already cleared. Each row below counts positive photo alerts. The routed and eligible columns show photo counts before the final decision.

| Cohort | Routed | Eligible | Joint veto | Control | Multi | Routed control | Routed multi |
|---|---:|---:|---:|---:|---:|---:|---:|
| archive Healthy / 11 | 7 | 0 | 3 | 2 | 2 | 3 | 3 |
| archive Blast / 17 | 12 | 0 | 17 | 17 | 17 | 17 | 17 |
| screen Healthy / 420 | 0 | 0 | 108 | 97 | 96 | 108 | 108 |
| screen Blast / 474 | 3 | 0 | 451 | 440 | 439 | 451 | 451 |
| benchmark Blast / 30 | 4 | 0 | 28 | 28 | 28 | 28 | 28 |
| benchmark Brownspot / 18 | 2 | 0 | 1 | 1 | 1 | 1 | 1 |

The 48 historical mask pairs remain pixel-identical to joint_veto at both grids. Preserving untouched masks does not establish improved detection on genuinely multi-leaf disease images.

## Paired checks

- Routed multileaf versus routed control changed 0 photos. Affected IDs were none.
- Versus joint_veto the routed multileaf branch cleared 0 healthy-labelled alerts. Affected IDs were none.
- It also cleared 0 blast-labelled alerts. Affected IDs were none.

Routed results (local) · Every image (local) · Execution record (local) · [Scoring script](../route20.py)

The fixed rule used SHA-256 `d972bad124248a0ab45e24f4af066a12b99f0513e0ee91ede0e5ea5f737f3fdd`. Route processing and mask checks took 15.9 seconds. The same small held archive and reused historical screen limit the inference. The frame-level labels provide no leaf outlines.
