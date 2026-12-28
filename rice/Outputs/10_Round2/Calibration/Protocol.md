# Predefined comparison

The selected starting weights are the locked 512 model in 09_Reviewed. The update sees only the original 164 training photos and the latest 95 individually approved annotations. The 30 development cases choose between two complete epochs using development IoU minus half the marked brown overlap at a fixed 0.90 cutoff.

The candidates were defined before scoring the updated weights on the historical benchmark. Each probability map is evaluated on the same two grids as earlier models. Native masks use a one-pixel closing and reject isolated regions under eight pixels, except in the raw model. The legacy 128 grid uses its own historical probability resampling step and drops only singletons with peak under 0.95. The two grids are separate operating resolutions. No change to the original scoring rules or to the eight-pixel photo alert.

| Name | Segmentation and checks |
|---|---|
| update | New 512 alone, raw cutoff 0.90 |
| clean | New 512 with the component cleanup |
| context | Clean plus a whole-photo check from the earlier 256 model, requiring peak of at least 0.85 |
| average | Mean of the previous and updated 512 maps with cleanup and the same photo check |
| verified | Earlier 512 geometry, new 512 support at least 0.80 within each component, cleanup and the same photo check |
| guard | Earlier 512 geometry, component support at least 0.70 from new 512, cleanup, requiring 256 peak at least 0.50 or new 512 peak at least 0.99 |
| old_filter | Earlier 512 with cleanup plus the 256 check. Control for how much comes from filtering alone. |

**Acceptance for this pilot** means at least 27/116 small matches and 2/52 tiny matches on the fixed 128 grid, at least 20/133 small on the native grid, fewer than 136 flags on 420 healthy photos and fewer than 1,140 unmatched predictions at 512. Report missed individual targets and blast-photo flag losses even if the totals pass. Among passing updated systems prefer retaining the original small targets and reducing healthy false flags. Favor higher blast flag count and simpler systems when similar. Treat the aggregate choice on reused benchmark results as exploratory. No claim of independent testing or of 116 separate biological lesions. Keep the reserved test set sealed.
