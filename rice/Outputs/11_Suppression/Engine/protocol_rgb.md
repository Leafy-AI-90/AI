# Frozen RGB hypotheses

Guard probabilities alone did not satisfy retention. The diagnosis review identified numerous potential neutral-background edge artifacts on this reused dataset. These additional candidates were fixed before their screen and benchmark evaluations. No fitting on the review sets. No changes to area or IoU scoring.

Use the same 128-grid evidence for the entire frame on both grids. Work on bicubic RGB at 128 pixels. Bright neutral background means every channel at least 150 and RGB range no more than 30. A connected group of at least three warm pixels within one pixel of predicted activity protects every RGB candidate. A warm pixel has red at least 15 counts above both green and blue. Constants are engineering hypotheses, without calibration to deployment lighting.

- paper tests at least half predicted area on bright neutral.
- rim tests at least 90% predicted area within two pixels of bright neutral.
- rim_streak tests at least 80% in that margin with a longitudinal streak of span 16 or more and an eight-to-one spatial aspect ratio.
- green tests at least 95% of predicted pixels dominated by green.
- rim_or_green is the predefined union.

All pixels of a vetoed frame are suppressed, never one scoring grid alone. We will check whether the existing hits survive and disclose every comparison. These rules were motivated by exploratory examination of screen cases, so results on that screen are exploratory.

