# Exploratory edge verifier

**Rejected.** It cleared 3/26 approved training alerts and 0/11 reserved unanimous false alarms. It suppressed one Unsure alert (Healthy0527) and three prior blast alerts (Rifat0166, Rifat0316, Rifat0402). It preserved all 40 Possible lesion only and 26 mixed alerts. Neither mask grid nor the archive alerts changed. The summary (local), changes (local) and mask results (local) compare against the same frozen joint_veto control.

This follow-up was designed after seeing losses in the earlier verifier. Its calibration used training data alone. Reusing the earlier reserved photos makes the result exploratory.

## Fit and calibration

- [Training](train_edge.py) used the same 46 verified trigger masks and 164 prior positive fit photos. The 823 positive examples include 418 original A proposals of at least 8 pixels on the 128 grid with at least one-quarter of their area overlapping projected annotations. Another 405 examples came from projected reference components, including 309 small, 69 tiny, and 27 larger components. These sets can overlap. The 823 examples do not represent unique lesions.
- The verifier learned 11 coefficients over 120 full-batch Adam steps. [Features](margin24.py) measure how much of each trigger is light and neutral, whether green and neutral regions lie on opposite sides, and whether pigment is present. [Guards](edge_model.py) protect strong context, substantial A support and any trigger without a continuing light margin. Every trigger must pass for a whole-photo veto.
- Initial training diagnostic (local) gave zero fit vetoes. Its per-region constraint protected five small or tiny projected labels on PS40. That photo also had 12 distinct positive proposals failing the margin rule. Before scoring, [photo-level calibration](edge24.py) protected each positive fit photo as a unit and chose the first cutoff among 0.05, 0.10 and 0.15 clearing three approved fit photos. The actual cutoff (local) was **0.10**. Fit protection (local) is a proxy on replay examples. It cannot guarantee retention on new images.

## Reproduction

Run from this folder with the prior environment, caches and adjacent Training folder intact. Use a fresh PNG path.

~~~powershell
.\run.ps1 -Task predict -Image 'C:\path\leaf.jpg' -Output 'C:\path\edge.png' -Grid 512
~~~

To reproduce training, copy this folder's Python scripts and run.ps1 to a fresh sibling directory. Run `.\run.ps1 -Task train` and then `.\run.ps1 -Task score` there. The edge wrapper reuses the primary scoring and live inference procedures with the edge model and its own calibration. The local score.py is an identical copy for hash verification. Scoring rewrites derived files in the run directory. Checkpoint (local) · Losses (local) · Training ledger (local) · Photo decisions (local) · Scoring hashes (local)
