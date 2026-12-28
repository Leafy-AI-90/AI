# Photo screening diagnosis

**The incumbent misses small, disconnected marks while confidently flagging leaf edges and other marks on healthy-labelled photographs.** Every screen photo comes from Rifat. These are source-label errors on photographs, not verified lesion diagnoses. No screen mask ground truth locates disease in these images. The 48 labelled mask pairs are a separate comparison.

## Where the errors enter

All results use the historical JPEG draft decoder. The alert requires a component of at least eight pixels with eight-neighbor connectivity on the **128 × 128 grid**. A is evaluated at 512. Its probability map is projected to 128 before the .90 pixel cutoff. The 256 context network is projected to 128 separately. Frozen replay (local) reproduced the flag, largest area and total area for all 894 photos under both A filtered and research combined.

| Stage | Healthy alerts / 420 | Blast alerts / 474 | Blast misses |
|---|---:|---:|---:|
| Raw A at .90 with the component rule | 136 | 456 | 18 |
| Context or high-peak guard | 123 | 452 | 22 |
| A filtered | 115 | 452 | 22 |
| Research combined | 113 | 452 | 22 |

For healthy photos, 198 had no pixel at .90, 66 had 1–7 total pixels and 20 had at least eight but no qualifying component. Of the 136 raw alerts the guard removed 13. Bright and chromatic vetoes removed seven more and detached-component rejection removed one. The new forest removed two more. Spatial correction preserves photo alerts by design.

For blast misses, three had no pixel at .90, eleven had 1–7 total and four had at least eight pixels split into smaller components. **Four raw alerts failed the guard** because neither the context peak reached .50 nor the projected A peak reached .99. The four are Rifat0295, Rifat0297, Rifat0563 and Rifat0608, with largest raw components of 10, 29, 9 and 13 pixels respectively. No later stage removed a further blast alert in this sample.

| Cohort | n | Median peak | Median context peak | Median largest raw component | Median raw area |
|---|---:|---:|---:|---:|---:|
| Healthy, A alert | 115 | .9981 | .8647 | 19 | 32 |
| Healthy, A clear | 305 | .7350 | .2436 | 0 | 0 |
| Blast, A alert | 452 | .9997 | .9871 | 63.5 | 112.5 |
| Blast, A clear | 22 | .9742 | .5596 | 6 | 6 |
| Healthy, combined alert | 113 | .9981 | .8647 | 19 | 32 |

All cohort statistics (local) use projected A scores and pixel counts at 128, with a separate native component column. The projected peak already reaches .99 in 106 of the 115 false alerts and 104 of the 113 residual ones. These sigmoid maxima do not represent calibrated probabilities that the whole leaf is diseased. The global context check also allows weak local support. Within the largest A-filtered region, 31 healthy and 35 blast alerts have context peaks below .50. A local threshold alone would put blast sensitivity at risk.

## Visual review of all 137 incumbent errors

Healthy contact sheets 1 (local), 2 (local), 3 (local), 4 (local), 5 (local), 6 (local). Blast misses 1 (local), 2 (local). Case-level index (local) links each ID to page and tile, with its decision stage, view changes and descriptive note.

Left is the whole photograph with the review crop in yellow. Right is a closer view. Teal outlines A filtered, orange marks raw-only support, and magenta ticks mark a peak when the raw threshold has no support. V indicates a forest veto. Each healthy photograph received one dominant cue from a visual review of the focus region. These are subjective, mutually exclusive descriptions. Locations of masks relative to leaves have no verified pixel labels here.

| Dominant cue | A filtered | Combined |
|---|---:|---:|
| Blade margin or background intersection | 51 | 50 |
| Tip or narrow end | 11 | 10 |
| Interior streak | 16 | 16 |
| Distinct interior spot | 16 | 16 |
| Pale patch | 7 | 7 |
| Object-like structure or occlusion | 6 | 6 |
| Faint or unclear | 8 | 8 |

The model traced long margins in Healthy0070 and Healthy0101 and visibly extended outside the blade in Healthy0053 and Healthy0436. Healthy0522 and Healthy0600 show an object-like feature and a finger respectively. Healthy0076 and Healthy0275 have distinct dark marks despite their source label. A mark could be non-specific damage, an acquisition artifact or label ambiguity. Appearance cannot establish an incorrect label. The two removed alerts were Healthy0058 near the edge and Healthy0238 near the tip. The latter includes background.

Missed photos show multiple scattered specks such as Rifat0024 and Rifat0427, tiny interior marks such as Rifat0226 and Rifat0442, and narrow discolored streaks such as Rifat0275, Rifat0297 and Rifat0549. Some responses fall at a margin. Rifat0519 and Rifat0521 have similar composition and discoloration. Distinct file identities need not represent distinct leaves. A photo-level alert could also light up the wrong mark, so the 452 retained photo alerts do not measure lesion recall.

## Why the veto transfers weakly

A had 11 approved Rifat positives in the earlier approved set (local). The later expanded set (local) includes 15. B and the independent veto use the later set. The 218 healthy originals are 186 Islam and 32 AACS, with no Rifat healthy photos in those training manifests. The 894 screen SHA-256 values in the earlier diagnostic roster (local) have no exact intersection with the 477-photo fit roster (local). This does not exclude related views.

| Healthy source | Photos | Raw A alerts | Forest eligible before incumbent filters | Below fitted forest cutoff |
|---|---:|---:|---:|---:|
| Islam training | 186 | 41 | 35 | 23 |
| AACS training | 32 | 4 | 3 | 0 |
| Rifat screening | 420 | 136 | 84 | 7 |

Train-only replay (local) uses the frozen forest. Training values are optimistic. The original forest manifest (local) reports 15 healthy rejections out of fold and zero eligible positive development photos. The seven Rifat raw rejections are diagnostic. Five are already cleared by the incumbent, leaving only two incremental removals. A raw blast rejection is also already blocked by the incumbent.

On the 115 incumbent false alerts, 51 bypass the forest. Overlapping protection conditions include peak at least .999 on 43 photos, largest region at least 48 on 24 and total area above 64 on 25. Of 64 eligible, 62 remain. In 25 of those 62, one component scores below .35 but another component reaches .35 and protects the entire photo. The decision includes some components too small to alert by themselves. This explains an implementation limit. It does not establish that relaxing this protection is safe.

The distribution also differs by camera setup. A neutral-bright area occupying at least 35% of the frame appears in 350/420 Rifat healthy, 129/186 Islam healthy and 0/32 AACS healthy. The proxy requires every channel ≥220 and channel range ≤24 at 128 pixels. This is only a background proxy. The pattern supports a source mismatch hypothesis, without isolating it as the cause.

## Orientation and reproduction

Of 115 incumbent false alerts, 94 persist in the original, horizontal flip and 90° turn. Of 22 original blast misses, six trigger on the flip, twelve on the turn and seven on the probability mean. That mean also loses seven previously alerted blast photos. Per-photo changes (local) and stability totals (local) distinguish recovered and lost identities. The [within-sample verifier](../WithinSampleCV/README.md) is a separate exploratory study.

Run diagnose.py, sheets.py and summarize.py in order from the existing project environment with RicePilot/Training, its .deps directory and Outputs/06_Code on PYTHONPATH. summarize.py requires the augmentation photo table. The overlay rendering and manual cue coding use the frozen records in screen.csv. No result here changes the active predictor.
