# Frozen probability-only candidate family

The reference is the exact round 10 guard_control. No training or parameter search. Target fewer than 123 screen alerts on healthy-labelled images with no lost blast screen flags, no lost matched small or tiny regions and at most 136 unmatched native components. This is exploratory evaluation on previously used images.

For both 128 and 512 outputs we inspect the same 128-grid fine and context probabilities and apply a single frame veto to the exact guard mask. A two-pixel Chebyshev neighbourhood of active fine pixels allows registration variation. A single island means one 8-connected guard component. The prediction uses neither filenames nor metadata. The unchanged screen flag rule is an 8-connected area of at least eight pixels at 128.

- local_agreement vetoes frames below .99 fine confidence without .5 context support nearby.
- island requires a single such island and stronger context disagreement, below .10 locally.
- weak_peak requires a single island with no .95 fine pixel and no .85 context confirmation.
- split_evidence tests strong context evidence elsewhere (at least .85) combined with absence near fine activity (under .10) and no .99 fine peak.
- orphan tests a single island opposed by the context model everywhere (under .05).

The different mechanisms use guard or model thresholds or conventional confidence margins. No cutoff sweep. We report failures as well as successes. A separate RGB family will test optical evidence independently of context.

