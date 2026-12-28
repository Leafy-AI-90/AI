# Horizontal view hypothesis

Compute the same 512 probability map on the horizontally reflected input and reflect it back before projection to 128. Keep network weights, grid, decoding, screen area, and target checks fixed. Test at both grids. Use a two-pixel surrounding band as for the earlier alignment test.
- mirror_alone vetoes a frame with no predicted pixels or neighbours reaching .5 under reflection.
- mirror_double requires local responses below .5 under reflection and also under the original 256 branch.
- mirror_rim vetoes only the previously defined suspect rim frames without .9 reflected evidence nearby.
- mirror_merge combines the frozen bright_union, mirror_double and mirror_rim. Evaluate union with detached component excision separately if the mirror family retains all required positives.
All comparisons remain exploratory. Prefer the simpler alternate route with no extra model calls unless an extra check provides further benefit without reducing retention.
