# Frozen pigment and local contrast experiments

First RGB attempts suppressed real marginal discoloration, as the 128-pixel image blurred a narrow brown streak into its green surroundings. New safeguard uses the image itself rendered at 512, not a magnified 128 input. These hypotheses follow inspection of mistakes, so the results are exploratory.

We retain the first family’s exact edge and background tests without changing their constants. For any suspect frame compute local pigment within one projected pixel of activity. Require 32 pixels of green tissue within the next three projected pixels, otherwise leave it unchanged. Protect a suspected edge if there is a connected warm streak of five fine pixels (red at least green, green at least four counts above blue, red at least eight above blue). A separate shade check protects low-light lesions when green falls below 80% of nearby green tissue with red at least 85% of green. Five fine pixels occupy less than one legacy pixel. This protects small discolored signals without relying on the frame label.

- rim_pigment adds warm streak protection to rim.
- rim_shadow also protects local dark spots.
- rim_discord requires both protections and no nearby context majority vote (below .5).
- paper_shadow combines background majority and both protections.
- guarded_union adds both protections to green or rim.

The intended primary method is rim_shadow, with rim_discord as the more conservative option in case of a failed retention check. We will present all five. No screen-optimized cutoff changes, model refitting or image-specific prediction branches. Both grids receive the same gate.
