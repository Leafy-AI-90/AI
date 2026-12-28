# Frozen comparison protocol

Apply all six prespecified operating modes to A, B, C, D, E and the additional legacy continuation control. New outcomes were unavailable when specified. We use the published 48 mask pairs and 894 labelled photos only for scoring. The 22 sealed images are excluded throughout. No test-time threshold adjustment, early stopping or model selection for training.

- Raw uses the model's foreground probability at least 0.90.
- Filtered replaces only the 512 map in the previous bright_union_debris pipeline. Context always comes from the unchanged res256 network.
- Four confirmers keep the entire previous filtered mask unless the candidate lacks any eight connected pixels at 0.90 on the 128 grid and a further cue is present. RGB means the previous chroma module's rim_or_green or rim_streak. Context means the 128-grid context probability peak is below 0.85. Both and either refer to these two cues. Suppression applies to the same image on both grids.

Use a photo flag of at least eight connected pixels at 128, irrespective of the requested mask grid. Use 8-neighbor connectivity. For component matching use maximum summed IoU assignment followed by IoU at least 0.5. Small areas are strictly below 32 at 128 or 512 at 512. Tiny areas are at most four or 64 respectively.

To replace the current pipeline require fewer than 115 healthy alerts, every one of 452 previously flagged blast photos, every matched small and tiny reference on both grids, zero unmatched 512 singletons and no increase above 136 unmatched native components. Compare same photo and component identities. Prefer fewer healthy alerts among qualifying modes, then fewer extra networks, then the more restrictive evidence rule. Resolve exact ties by the trial order. Report gains and regressions even when a mode fails.

