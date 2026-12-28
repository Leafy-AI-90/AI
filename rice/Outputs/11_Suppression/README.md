# Suppression benchmark

**bright_union_debris removed 8 previously flagged healthy-labelled photos and added 0.** Healthy-labelled alerts changed from 123/420 (29.29%) to 115/420 (27.38%), a reduction of 1.90 percentage points. All 452 previously flagged blast-labelled photos were retained out of 474 (95.36%). These photo-level labels do not establish disease status or correct localization.

Every previously matched small reference was retained on both grids, including both tiny matches on each. The current scores are 27/116 and 23/133. Unmatched 512-grid regions changed from 136 to 136. Unmatched regions on the blast photos can arise from boundary mismatches, fragments or false alarms.

Resolved photo IDs include Healthy0120, Healthy0130, Healthy0134, Healthy0200, Healthy0206, Healthy0258, Healthy0511, Healthy0512. All changes by method (local) · Original and current flags (local) · Same target IDs (local)

## Evidence and limits

The comparison includes 26 new candidate rules and 17 prior configurations including the unchanged control. The screen had been used for earlier comparisons, visual review and subsequent candidate design. The results are exploratory. Retaining every observed hit cannot guarantee no sensitivity loss on other cameras, lighting or leaves. No held-out field trial was conducted.

Scoring requires at least eight connected predicted pixels on the original 128 grid to flag a photo. For the separate 48 mask pairs, assignment uses one-to-one region matching at IoU of at least 0.50 with eight-connected regions. The 30 blast-labelled photos contribute pooled IoU and region scores. The 18 brown-spot photos measure marked pixel confusion. The 116 small components occupy fewer than 32 pixels on the 128 grid. The 133 small components on the 512 grid use the same area fraction. The different connected-component counts arise from resizing. Tiny means up to four legacy pixels in area.

The exact file hash sets of the 240 prior training photos, 30 development photos, 48 mask pairs and 894 screening photos do not overlap. The two checkpoint hashes were verified. Different views of the same plant cannot be ruled out. Part of the training material came from the same collection as the screen. Scope (local)

## Re-encoding check

- q85 retained 452/452 original blast alerts, with 114 healthy-labelled alerts. 8 healthy vetoes persisted from the original render.
- scale75 retained 452/452 original blast alerts, with 113 healthy-labelled alerts. 8 healthy vetoes persisted from the original render.

Only the RGB evidence was changed. Both sets of neural evidence was held fixed. q85 means a quality-85 JPEG round trip with 4:2:0 chroma subsampling. scale75 means a bicubic resize to 75% of decoded width and height before applying the RGB check. These tests cannot measure the full network response to compression, cropping or camera changes. Perturbation results (local)

## Selected and earlier configurations

All results below use the previously fixed eight-pixel alert rule. Small columns show counts at 128 and 512. Lower healthy alerts and fewer unmatched fragments are preferable only if sensitivity is retained.

| Configuration | Healthy /420 | Blast /474 | Small /116 | Small /133 | Unmatched 512 | IoU 128 |
|---|---:|---:|---:|---:|---:|---:|
| run01 | 97 | 370 | 6 | 7 | 113 | 25.00% |
| previous | 103 | 397 | 8 | 6 | 256 | 29.29% |
| head_only | 141 | 431 | 11 | 7 | 264 | 29.96% |
| encoder | 83 | 402 | 7 | 8 | 221 | 32.50% |
| with_annotations | 81 | 422 | 9 | 7 | 224 | 28.57% |
| all95 | 71 | 400 | 9 | 9 | 210 | 29.95% |
| res256 | 54 | 363 | 8 | 10 | 215 | 30.18% |
| res512 | 136 | 456 | 27 | 20 | 1140 | 30.80% |
| mobile_generic | 128 | 370 | 12 | 11 | 188 | 47.72% |
| update | 138 | 455 | 26 | 19 | 1123 | 30.23% |
| clean | 138 | 455 | 26 | 23 | 142 | 30.22% |
| context | 65 | 386 | 26 | 23 | 141 | 29.91% |
| average | 65 | 386 | 26 | 23 | 140 | 30.18% |
| verified | 64 | 386 | 27 | 23 | 135 | 30.41% |
| guard | 125 | 452 | 27 | 23 | 136 | 30.79% |
| old_filter | 64 | 386 | 27 | 23 | 135 | 30.41% |
| guard_control | 123 | 452 | 27 | 23 | 136 | 30.79% |
| bright_union_debris | 115 | 452 | 27 | 23 | 136 | 30.79% |

The generic MobileNet reference deliberately marked both classes and covered 74.88% of brown-spot pixels. Internal seed trials and ensembles were scored only on the original available partitions. Prior internal trials (local) · Other generic logs (local) · Complete table (local) · Both grids (local) · Screen (local) · Fragmentation (local)

## New rules and observed regressions

Pass means fewer healthy alerts, no previously flagged blast photo or small reference lost, no extra unmatched 512-grid components and no new native singletons. It is a benchmark condition only.

| Rule | Healthy alerts | Lost blast | Lost small 128 | Lost small 512 | Unmatched 512 | Pass |
|---|---:|---:|---:|---:|---:|---|
| local_agreement | 120 | 1 | 0 | 0 | 136 | no |
| island | 123 | 0 | 0 | 0 | 136 | no |
| weak_peak | 123 | 0 | 0 | 0 | 136 | no |
| split_evidence | 123 | 0 | 0 | 0 | 136 | no |
| orphan | 123 | 0 | 0 | 0 | 136 | no |
| bright_rim | 117 | 0 | 0 | 0 | 136 | yes |
| bright_streak | 121 | 0 | 0 | 0 | 136 | yes |
| bright_union | 116 | 0 | 0 | 0 | 136 | yes |
| light_only | 118 | 0 | 0 | 0 | 136 | yes |
| mirror_alone | 123 | 0 | 0 | 0 | 136 | no |
| mirror_double | 123 | 0 | 0 | 0 | 136 | no |
| mirror_rim | 123 | 0 | 0 | 0 | 136 | no |
| mirror_merge | 116 | 0 | 0 | 0 | 136 | yes |
| rim_pigment | 123 | 0 | 0 | 0 | 136 | no |
| rim_shadow | 123 | 0 | 0 | 0 | 136 | no |
| rim_discord | 123 | 0 | 0 | 0 | 136 | no |
| paper_shadow | 123 | 0 | 0 | 0 | 136 | no |
| guarded_union | 122 | 0 | 0 | 0 | 136 | yes |
| paper | 121 | 1 | 0 | 0 | 136 | no |
| rim | 109 | 4 | 0 | 0 | 136 | no |
| rim_streak | 118 | 2 | 0 | 0 | 136 | no |
| green | 120 | 1 | 0 | 0 | 136 | no |
| rim_or_green | 107 | 5 | 0 | 0 | 136 | no |
| debris | 122 | 0 | 0 | 0 | 136 | yes |
| bright_union_debris | 115 | 0 | 0 | 0 | 136 | yes |
| light_only_debris | 117 | 0 | 0 | 0 | 136 | yes |

## Reproduction

Run [the benchmark script](Benchmark/run.ps1) from PowerShell. It reads the previous frozen maps and the stored candidate veto caches, derives new masks and recomputes paired scores. It also verifies RGB evidence for the 575 baseline positives and runs the fixed perturbations. Source photos, weights and the previous benchmark remain unchanged.

## Method and verification

The selected rule uses the previous guard_control probabilities. It suppresses glare-like alerts using RGB evidence and local contrast, then removes isolated components on neutral backgrounds. Model weights and the eight-pixel threshold remain unchanged. No reflected input is needed.

All 30 blast-labelled prediction masks matched the control pixel for pixel at both sizes. On BROWNSPOT2_006.jpg the filter removed four predicted pixels at 128 and 63 at 512 outside marked areas. Brown-spot confusion and pooled IoU stayed unchanged.

The table includes eight earlier SegFormer selections, the generic MobileNet reference and eight Round 2 configurations including the control. The candidate search includes probability checks, RGB and optical checks, glare, reflection and component removal. The separate reflected view did not improve the selected result. It cost about 101 seconds of extra neural inference on 894 photos, or 113 ms per photo, with six CPU threads and batches of eight.

Healthy-labelled alerts are a proxy for false positives. A flag on a blast-labelled image may come from a different object. The strongest preservation evidence is the exact mask comparison, which covers just 30 blast-labelled photos. The quoted rates are descriptive after candidate selection.
