# Secondary exploration

Two independently developed modules are evaluated after the original study. Their authors do not receive fixed evaluation results before locking code and calibration. All gates, datasets and metric definitions use the [original protocol](../Benchmark/protocol.md). No released model can be replaced in this comparison. No post-evaluation parameter changes or recalibration. Prospective tests still require fresh data.

1. Reproduce A_filtered on the same grids and photos.
2. Apply spatial.refine to the A_filtered mask at each evaluated size.
3. Apply veto.veto once per photo to the original A_filtered 128 mask. If true, empty the A_filtered output at both sizes. Otherwise return A_filtered unchanged.
4. Compute the same veto on the original A_filtered 128 mask. If true, empty the output at both sizes. Otherwise return the spatial refinement unchanged.

Every method receives the same original photo orientation and native 512 A / 256 context / 512 B maps. The screen decision remains eight connected foreground pixels on the 128 grid. A check on the same 23 external healthy photos follows the primary comparisons. Results are exploratory regardless of outcome.
