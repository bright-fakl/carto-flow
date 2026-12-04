# How Compaction Works

[`compact_coverage`](../reference/compaction/api.md) makes the regions of a polygon coverage rounder while each region keeps its area. It changes shapes only. Sizing regions by data is the task of a cartogram; compaction can be applied to a map as it is or to the result of a cartogram.

## The mesh

The borders of the coverage become a mesh whose vertices are shared by all regions that meet there. Moving a vertex moves every border through it, so neighbors cannot separate or overlap along a border.

Borders and coasts are resampled at a spacing of about 1/20 of the square root of the mean region area. Detail finer than that is lost. Small detached parts, below 1 % of the area of their region, are not meshed: they keep their shape, follow the nearby land, and are placed in the nearest free water, apart from land and from each other.

## What is minimized

The vertex positions minimize

$$
E = (1 - s)\,E_\text{position} + s\,E_\text{tension} + \mu\,E_\text{coast}
$$

subject to one area constraint for every polygon.

| Term | Meaning |
|------|---------|
| $E_\text{tension}$ | Total boundary length, relative to the total circumference of disks with the same areas |
| $E_\text{position}$ | Mean squared distance of the vertices from their original positions, in units of the region area |
| $E_\text{coast}$ | Mean squared distance of the coast from the original outline; vertices may slide along the outline |

The weight $s$ is `strength` and $\mu$ is `coast_weight`. A stretch of coast counts once in $E_\text{tension}$. A shared border counts $2 - k$ times, where $k$ is `stickiness`.

Without the two pulls (`strength=1`, `coast_weight=0`) the regions behave like soap bubbles in a plane: their walls are circular arcs, a wall between two equal regions is straight, and three walls meet at angles of 120 degrees.

![Three squares without compaction, with increasing strength, and with a large coast weight](../generated/diagrams/compaction_strength.png)

With the default weights the pull toward the original positions bends the walls away from arcs, and the pull on the coast keeps the outline of the map recognizable.

## Stickiness

`stickiness` sets what a shared border costs relative to coast. At 1 it costs as much as a stretch of coast, as between soap bubbles. At lower values it costs more, so shared borders become shorter and are released sooner, and at 0 neighbors touch without clinging: a shared border costs as much as the two coasts it would turn into.

![Two squares compacted with stickiness 1, 0.5 and 0](../generated/diagrams/compaction_stickiness.png)

## Changes of neighbors

Compaction cannot keep every neighbor relation: some borders shrink to nothing, and some regions have thin parts that rounding removes. The mesh is changed in two ways, after which the minimization continues.

**Short borders.** A shared border that becomes shorter than 1/20 of the square root of the area of its smaller region is released. The two regions part, and the two neighbors at its ends meet; at the coast, open water reaches in instead.

**Thin arms.** Where the boundary of a region folds back on itself within a short distance, the region has a thin arm. If a releasable border runs along the arm, it is released; otherwise the arm is drawn back and the space goes to the neighbors. The region keeps its area elsewhere.

The thin-arm test looks at the current shape and does not depend on `strength`. With weak compaction (a low `strength` or a high `coast_weight`), thin parts that the input already has, such as a panhandle, are cut before tension has widened them, so a gentle setting can change more neighbors than a moderate one. `cut_thin_arms=False` switches the test off: thin parts then stay as far as tension leaves them thin, and neighbors change only where a border becomes very short.

Some borders are never released:

- The last land connection between two regions, a border with coast at both ends, unless `allow_split=True`.
- Borders whose release would open water that is enclosed by land.
- Borders that were released and would have to be restored.

## Areas

The areas are constraints, not a term of the energy: after every step the vertices are projected back onto the target areas. By default the targets are the input areas. With `target_areas` they are proportional to the given values at an unchanged total area; the mesh first moves to the new areas in small steps. This is meant for differences of the size of the remaining errors of a flow cartogram. Larger differences distort the shapes and change neighbors, because compaction has no mechanism that distributes area change over the whole map as a cartogram does.

## No crossings

A step is accepted only if no two parts of the boundary move toward each other by as much as their distance. Borders therefore cannot cross. Because the test concerns relative movement, a narrow part can still move as a whole.

## Limits

- The input must be a clean coverage. Borders that do not match are treated as separate coasts.
- The method is meant for maps of the size of countries or states. Run time grows faster than linearly with the number of regions, and maps with hundreds of regions may stop at the maximum number of mesh changes while thin strips remain.
- A region that misses its target area by more than 1 % is reported in a warning.
- Very large changes of target areas can open small holes.
