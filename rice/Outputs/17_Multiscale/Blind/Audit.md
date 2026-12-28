# Supplementary veto audit

**The three extra removals reproduced.** Joint dropped from 111 to 108 alerts among 420 healthy-labelled photos. All 451 native blast-alert IDs out of 474 remained, with no additions. External alerts stayed at 2/23. Relative to A_filtered, six healthy flags cleared. Three already cleared under combined.

Fresh predictions (local) confirmed joint alerts on Healthy0116, Healthy0191 and Healthy0228 with 18, 23 and 15 positive pixels at 128. The locked rule rejected Healthy0116 for green-dominant evidence. The other two lacked aligned context support and sufficient warmth. These labels cannot confirm biological health.

The [replay](replay.py) verified file locks, recomputed the rule independently on joint positives, and checked all photo decisions by ID. Only 155 of 451 blast and 87 of 111 healthy alerts met the core area gate. Both the [scorer](Benchmark/score.py) and [live implementation](Benchmark/live_extra.py) enforce prior joint eligibility before calling the rule. Inference uses RGB and A/context probabilities. No label, filename, ID or source enters the decision.

All 96 paired masks were pixel-identical to joint. Independent scoring against archived labels reproduced 39/116 and 33/133 small matches, including 7/52 and 6/67 tiny matches. The [primary limitations](../Audit/README.md) remain, including two lost larger matches against combined, 142 unmatched components and 19 split references at 512. The veto cannot restore missed detections or repair boundaries. This exploratory test reused existing samples. The primary decision is unchanged.
