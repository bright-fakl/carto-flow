# Non-contiguous Cartogram

## Overview

A non-contiguous (Olson) cartogram keeps the shape of every region and scales it about its own center so that its area is proportional to its value. The regions do not touch, so there is no distortion of the shapes, no solver and no convergence to check. The cost is that the map no longer tiles the plane, and that the regions of low density become small.

`create_noncontiguous_cartogram(gdf, column)` takes the area of a region as

$$
A_i' = \frac{v_i}{\rho}
$$

for one reference density $\rho$ (value per unit of area) that is the same for all regions, and scales the region by the linear factor $s_i = \sqrt{A_i' / A_i} = \sqrt{(v_i / A_i) / \rho}$.

## The reference density

The only choice that changes the map is $\rho$. The factor of a region is 1 when its own density $v_i / A_i$ equals $\rho$, larger when the region is denser.

- **`reference="densest"`** (default) sets $\rho$ to the highest density of any region. That region keeps its size, every other region is smaller, and no region grows. Every area is proportional to its value. The price is that regions that are much less dense than the densest one are small: with US states and population, DC is the densest region and 43 of 49 states fall below 5 % of their area.
- **`reference="largest"`** sets $\rho$ to the density of the region with the largest value, as the Olson cartogram of the R package `cartogram` does by default. The largest region keeps its size, but every region that is denser would have to grow: with population, California is the reference and 11 of 49 states are denser, New Jersey would grow to 4.6 times its area and DC to 41.6 times.
- **`reference_region`** names a region (by its index label) that keeps its size: $\rho$ is the density of that region. This is the way to leave out an outlier. DC is 9 times as dense as New Jersey, the next densest state, so under `"densest"` the median state has a scale of 0.10 and 43 of 49 states fall below 5 % of their area. With `reference_region` set to New Jersey the median scale is 0.30 and 16 states fall below 5 %; only DC is denser than the reference, so it is kept at its size (smaller than proportional) or, with `max_scale=None`, grows to 3.0 times its linear size (9 times its area) and overlaps its neighbors. It cannot be combined with `reference="largest"` or a number.
- **A number** sets $\rho$ directly, in value per unit of area of the coordinate system. A smaller $\rho$ makes all regions larger.

`max_scale` limits the linear factor. With the default of 1 nothing grows, and a region that would have to grow is kept at its size; it is then smaller than proportional, a `UserWarning` counts these regions, `NoncontiguousCartogram.capped` marks them and `area_error_pct` gives the error. A larger `max_scale` lets regions grow (and overlap their neighbors), and `None` sets no limit.

## Drawing order

A region that grows overlaps its neighbors. `NoncontiguousCartogram.plot` draws the regions in order of decreasing area, so a region that grew lies under the smaller ones and does not hide them. The original outlines are drawn first of all.

## Multipolygons

A region with several parts (islands, exclaves) can be scaled in two ways, chosen with `multipart`.

- **`"group"`** (default) scales the region as one shape about its centroid. The region stays a smaller copy of itself: the parts keep their sizes relative to each other and the distances between them shrink with the region. This treats a region as one unit, as the Olson cartogram does. A part that is far from the others moves toward the centroid of the region, which can lie in the sea or outside every part.
- **`"parts"`** scales each part about its own centroid. Every part stays at its place, on its own land, and the gaps between the parts grow in proportion to the parts, so the region looks more fragmented.

For a region with one polygon the two are the same.

## Scope

Values must be finite and non-negative. A region with the value 0 becomes a polygon collapsed to a point (zero area) at its position (the row is kept, its scale factor is 0); such a polygon is also accepted as input with the value 0. With `projection=None`, a geographic coordinate system gives areas in square degrees, and `create_noncontiguous_cartogram` warns.

## Areas on the earth

With the default `projection="auto"`, data that is not in an equal-area projection is projected before the computation,
and data that covers the earth is scaled region by region, each in its own Lambert azimuthal equal-area projection. The
output is in the coordinate system of the input, and the reference density is in value per square meter. See [Cartograms for global data](../how-to/global-data.md).
