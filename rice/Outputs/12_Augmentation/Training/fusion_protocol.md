# Separate post-study uncertainty hypothesis

Defined after inspecting only aggregate results from the augmentation trials. No individual failed screen cases were examined to choose this hypothesis. Keep the original candidate scores, selected model and validation untouched. This is exploratory and uses no independent evaluation data.

Test a single whole-frame rejection rule at both grids. Preserve the incumbent A filtered segmentation except where three conditions all hold.

1. The healthy-augmented E predictor does not exceed the original eight-pixel alert rule, using the existing threshold of 0.90 and eight-connected area. An area of exactly eight still triggers an alert and is kept.
2. None of B, C or D has a high-confidence peak at least 0.99 within the incumbent's active pixels or their two-pixel context, as projected to 128. This uses the incumbent guard's confidence override and the prior spatial agreement tolerance.
3. The frozen 256 context model does not reach 0.85 anywhere in that same area. This is its old threshold.

Thresholds are fixed. All three augmented models start from the same checkpoint so their evidence is correlated. This is a conservative agreement test, not independent statistical replication. Eligibility requires fewer than 115 healthy-labelled alerts, preservation of all 452 previously flagged blast IDs and small/tiny target hits at both grids, no increase in 512 unmatched components and zero native unmatched singletons.

