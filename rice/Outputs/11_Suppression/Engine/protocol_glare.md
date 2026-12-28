# Local brightness hypotheses

The first set accepted light yellow streaks as brown discoloration. An optical alternative checks whether a suspected margin actually darkens against adjacent green foliage. Reuse rim, rim_streak and the same 512-pixel warm and brightness constants from the previous rounds. Local green must drop by 20% for warm streak protection, or by half for protection regardless of colour. Keep the minimum 5-pixel warm or deep-dark footprint. This is a different AND relationship, no threshold sweep.

- bright_rim applies this protector on suspected margins.
- bright_streak applies the protector to the prespecified streak geometry.
- bright_union combines bright_rim with the frozen guarded_union.
- light_only is a conservative union requiring the margin's lower quartile of green intensity to exceed the reference median, plus the frozen guarded_union.

For a uniform gain with all current retentions, favour light_only when it preserves the other methods' gain, otherwise use the candidate with the best retention and greatest healthy-alert reduction. Cases from the reused diagnostic screen motivated this test. No training or external validation claim.
