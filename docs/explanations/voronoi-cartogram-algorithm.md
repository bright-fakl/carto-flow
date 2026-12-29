# Voronoi Cartogram Algorithm

## Overview

A Voronoi cartogram represents each region as a Voronoi cell whose area is
proportional to a data variable. Rather than deforming polygon boundaries
(as in flow cartograms), the algorithm moves a set of generator points —
initially placed at geometry centroids — until each point's cell has the
correct target area. Without weights the result approximates a **Centroidal
Voronoi Tessellation** (CVT): a tessellation of equal-area cells where every
generator is the centroid of its own cell. With weights the cells are
**power cells** (see [Cells with target areas](#cells-with-target-areas-power-diagrams)): convex
polygons with straight edges whose areas are proportional to the weights.

The implementation lives in the
[`fields/`](https://github.com/bright-fakl/carto-flow/tree/main/src/carto_flow/voronoi_cartogram/fields) package.
The entry point is `create_voronoi_cartogram()`
([`api.py`](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/voronoi_cartogram/api.py)).

Two arguments set the cells and the outline: `area_control` (equal or weighted areas, or plain Voronoi cells) and
`elasticity` (a rigid or an elastic outline). On the sphere (`projection="sphere"`) the areas are always controlled and
the outline is rigid.

## A Step at a Time

The two animations run on the same toy map, an island with eleven regions, and start the points at the centroids of
the regions. A run repeats one step until the points settle. The animations show the first steps as motions and the
later ones as single frames; the motion between two states is drawn for the eye only.

### Relaxation Only

![Plain cells on an island: the cell sizes are very unequal at the start; step by step every point moves to the middle of its cell and the cells become evenly spread and of roughly equal size](../generated/diagrams/voronoi_relaxation.gif)

With `area_control=False` every place belongs to the nearest point. A step builds these cells and moves every point to
the middle (the centroid) of its cell. A moved point has other places nearest to it, so the next cells differ and have
new middles. Repeating this spreads the points evenly. Large cells shrink and small cells grow, to roughly but not
exactly equal sizes.

### Relaxation and Resizing

![Cells with unequal targets on an island: each step first resizes the cells to their target areas with the points at rest, then moves the points to the middle of their cells, which gives new cells that miss their targets until the next step](../generated/diagrams/voronoi_area_control.gif)

With area control, here with unequal weights, each step has two halves.

1. **Resize.** The points stay. Every cell has one number, its offset, and raising it moves the borders of the cell
   outward. The offsets are solved until every cell has its target area. For any positions of the points there are
   offsets that give these areas, so one step reaches them.
2. **Move.** Every point moves to the middle of its cell. The cells now belong to other positions: their shapes change,
   and with them their areas, so they miss their targets again.

The next step solves the offsets once more. The moves get smaller from step to step, and so do the misses. The areas
are right after the first half of every step; repeating is needed because the points and shapes settle only over many
steps. The equations behind the offsets are in
[Cells with Target Areas](#cells-with-target-areas-power-diagrams).

---

## Mathematical Foundation

### CVT Condition

Given $G$ regions with weights $w_1, \ldots, w_G$ and a convex outer
boundary $\Omega$, a CVT satisfies:

$$
\mathbf{p}_i = \frac{\int_{V_i} \mathbf{x} \, \rho(\mathbf{x}) \, d\mathbf{x}}{\int_{V_i} \rho(\mathbf{x}) \, d\mathbf{x}}
$$

where $V_i$ is the Voronoi cell of generator $\mathbf{p}_i$ and $\rho$ is a
density field proportional to the target weights. For uniform density within
each cell this reduces to: each generator equals the area-weighted centroid
of its cell.

### Error Metric

The output cells are judged by the **mean area error**
`metrics["mean_area_error_pct"]`, the mean of $|a_i / a_i^{\text{target}} - 1|$
over the final polygons (and `max_area_error_pct`, its maximum).

`convergence_history` records the **largest step** of every iteration, the
distance that the generator that moved furthest has moved, in CRS units (meters
on the sphere). It is what a run converges on (see
[Convergence Criteria](#convergence-criteria)).

### Lloyd Relaxation Update

Each iteration moves every generator toward the centroid of its cell, a step of
**Lloyd relaxation**:

$$
\mathbf{p}_i^{\text{new}} = \mathbf{c}_i
$$

where $\mathbf{c}_i$ is the centroid of cell $V_i$. With area control the cells are power cells whose offsets are
solved before every step, so that they have their target areas (see
[Cells with target areas](#cells-with-target-areas-power-diagrams)). Springs and the generator anchor, both off by
default, change the target of a step.

---

## Computational Pipeline

```mermaid
---
displayMode: compact
config:
  theme: neutral
---
flowchart LR
    subgraph Init[INITIALIZATION]
        direction TB
        I1[Compute target areas<br/>from weights]
        I1 --> I2[Optional: prescale<br/>disconnected components]
        I2 --> I3[Initialize generators<br/>at geometry centroids]
        I3 --> I4[Build outer boundary<br/>from unary union]
    end

    subgraph Loop[ITERATION LOOP]
        direction TB
        L1[Solve offsets for the target areas<br/>power cells, with area control]
        L1 --> L2[Compute centroid<br/>of each cell]
        L2 --> L3[Move generators<br/>to the centroids]
        L3 --> L4[Constrain points<br/>inside boundary]
        L4 --> L5[Optional: topology repair]
        L5 --> L6[Largest step of a generator]
        L6 --> L7{Settled, stalled<br/>or max_iter?}
        L7 -->|No| L1
        L7 -->|Yes| L8[Return VoronoiCartogram]
    end

    Init --> Loop

    classDef hidden display: none;
```

### Initialization

1. Compute target areas: $a_i^{\text{target}} = w_i \cdot A_{\text{total}} / \sum w_j$, where $A_{\text{total}}$ is the area of the outer union boundary.
2. Optionally prescale disconnected components (see [Prescaling](#prescaling)).
3. Place one generator at each geometry's centroid (or, if the centroid falls outside the geometry, at a point inside its largest part). On the sphere the centroid is the area centroid on the sphere. Neither point depends on where the vertices are along the edges.
4. Build the outer boundary polygon as `unary_union(geometries)`, optionally simplified by `options.simplify_tol`.

### Per-Iteration Steps

**Cell computation**: the cells are computed as polygons clipped to the outer boundary, and measured exactly. With
`area_control=True` they are power cells with solved offsets; with `area_control=False` all offsets are zero, which
gives plain Voronoi cells.

**Centroid**: the centroid $\mathbf{c}_i$ of cell $i$ is the area centroid of the
part of the cell inside the outer boundary, computed from the cell polygon. Distances
are straight lines: a cell can reach across water to land on the other side of a bay or lake.

**Update**: $\mathbf{p}_i \leftarrow \mathbf{c}_i$. With `VoronoiOptions(generator_anchor=a)` the target
$\mathbf{c}_i$ is replaced by $(1 - a)\,\mathbf{c}_i + a\,\mathbf{s}_i$, where $\mathbf{s}_i$ is the generator's
starting position (see [Flow Pre-morph and Generator Anchor](#flow-pre-morph-and-generator-anchor)). With
`adjacency_spring` or `intra_group_spring`, a pull toward input neighbors that have drifted apart is added.

**Boundary constraint**: any generator that drifts outside the outer boundary is hard-snapped back to the nearest boundary edge point.

**Bouncing generators** (flat maps): a generator whose move reverses the one before it, eight times in a row, is
bouncing between two spots, for example where a spring pulls against the relaxation. Its step is then halved at each
further reversal, and doubles again after eight moves in a row that do not reverse.

---

## Cells with Target Areas: Power Diagrams

Plain Voronoi cells of centroidal generators have roughly equal areas, so
they cannot represent weights by themselves. With `area_control=True`, each point $\mathbf{x}$ belongs to the
generator that minimizes the **power distance**

$$
|\mathbf{x} - \mathbf{p}_i|^2 - \lambda_i,
$$

with one offset $\lambda_i$ per generator. The border between two cells is the
straight line where both power distances are equal, so every cell is the
intersection of half-planes: a convex polygon (before clipping to the outer
boundary) that shares its edges exactly with its neighbors. Raising
$\lambda_i$ grows cell $i$.

**Every iteration** has two halves. First, with the generators fixed, the
offsets are solved until every cell is within 0.1 % of its target area. Then,
with the cells as they are, every generator moves to the centroid of its cell.
The offsets move along: each is changed so that the generator has the same power
distance to that centroid as before, which keeps the next solve short. The
areas are therefore right at every iteration, and the iterations only settle
where the cells lie and what shape they have. Without weights the targets are
equal.

**A weight of zero** gives a target area of zero. The generator takes no part in the cells and stays where it is. Its
cell is a polygon collapsed to a point at the generator.

**The solve.** For fixed generators, offsets that give every cell its target
area exist and are unique up to a common constant; they maximize a concave
function whose gradient is the area deficit and whose Hessian has the entries

$$
\frac{\partial a_i}{\partial \lambda_j} = -\frac{L_{ij}}{2\,|\mathbf{p}_i - \mathbf{p}_j|}, \qquad
\frac{\partial a_i}{\partial \lambda_i} = \sum_{j \ne i} \frac{L_{ij}}{2\,|\mathbf{p}_i - \mathbf{p}_j|},
$$

where $L_{ij}$ is the length of the shared edge inside the boundary. A damped
Newton method solves for the offsets. A cell that a step leaves without land
gets its offset raised until it holds some again. The power diagram comes from
the lower convex hull of the lifted points
$(\mathbf{p}_i, |\mathbf{p}_i|^2 - \lambda_i)$, and areas, centroids and edge
lengths are computed from the vertices of the cells clipped to the boundary. The
targets are weight-proportional shares of the current boundary area, which an
elastic outline may change. The returned cells are solved until every one is
within `VoronoiOptions.area_error_tol` (default 1 %) of its target.

The run reports `converged=False`, with a warning that states the mean and
maximum errors, whenever the mean area error of the result exceeds
`area_error_tol`.

**Limits.** The areas are right whatever the positions, but the shapes are not:
when the positions have not settled (a small `n_iter`), many generators lie far
from the centroid of their cell or outside it, and small cells can become thin
slivers. A convex cell clipped to a non-convex boundary can also split into
several parts across a bay or lake.

---

## Plain Cells

With `area_control=False` all offsets are zero: every place belongs to the nearest generator. The areas are not
controlled. Relaxation makes them roughly, not exactly, equal, and the run is not judged by its area errors.
`metrics["mean_area_error_pct"]` still states how far the areas are from equal shares, or from shares of the `weights`.
`weights` size the regions before the run through `premorph` or `prescale_components`; without either, they raise a
`ValueError`. The sphere has no plain cells.

---

## Sensitivity to the Input

Cells that share no border with each other can often be arranged in more than one stable way. Where two arrangements
are close, a small difference of the input (start points or weights) can grow over the iterations until another
arrangement is reached. Differences of some meters leave the result unchanged; differences that are not small compared
with the cells can rearrange a part of the map. `generator_anchor` holds the generators nearer to where they started.

---

## Convergence Criteria

On flat maps the run stops at the first satisfied condition:

| `stop_reason` | Condition | `converged` |
|---|---|---|
| `"settled"` | the largest step of an iteration stays below 1 % of the square root of the mean cell area for 10 iterations (`tol=None`) | `True` |
| `"stalled"` | the median over 100 iterations of the largest step has not fallen by 10 % for 300 iterations (`tol=None`) | `False`, with a warning |
| `"tol"` | the largest step of one iteration is below `tol`, in CRS units | `True` |
| `"step_limit"` | `n_iter` iterations are done (default 2000) | `False`, with a warning |

Both rules of `tol=None` wait until an elastic outline has stopped. A number as
`tol` replaces them, so `tol=0` runs `n_iter` iterations. `converged` is also
`False` when the mean area error of the result exceeds `area_error_tol`.

The areas are right after every iteration, so what takes time is settling the
positions: tens of iterations for the US states, around a hundred for the
congressional districts, and several hundred for the counties with population
weights. A larger `tol` stops earlier, with cells that are a little less regular.
A run stalls when something keeps moving the generators, as
`intra_group_spring` still can on a weighted map.

On the sphere there is no such monitor: `n_iter` defaults to 30.

---

## Prescaling

When `VoronoiOptions(prescale_components=True)`, each group of geometrically
connected polygons is uniformly scaled to its collective target area **before**
the Lloyd iteration starts. This is the same routine used by the flow cartogram
(`prescale_connected_components()` from
[`geo_utils/prescale.py`](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/geo_utils/prescale.py)).

A group that shrinks is scaled fully; a group that grows stops before it overlaps another group.

Prescaling brings the areas closer to their targets at the start, allowing faster
convergence with fewer iterations. It is particularly effective when some regions are far from their
target areas at the start.

With `premorph`, the flow cartogram morph pre-scales its components too (it
converges in fewer iterations on inputs with disconnected parts), unless the
`MorphOptions` given as `premorph` sets `component_scaling` itself, `"none"` or
`"prescale"`. `MorphOptions.component_scaling` is None by default, which means
`"none"` and lets `create_voronoi_cartogram` decide. The scaling of the Voronoi run
itself is applied to the morphed regions and stays necessary: it matches the
component areas to the weights. After a `premorph` with `component_scaling="flow"` the
components already have their sizes, and the Voronoi run does not pre-scale.

---

## Boundary Behavior

By default the outer boundary is **fixed**: generators are constrained inside
it and the boundary polygon does not change.

**`elasticity=e`**, with $e \in (0, 1]$: the boundary vertices are advected by an
FFT-derived velocity field, so the outline flexes to accommodate large area
changes. The field is computed on a grid of `VoronoiOptions.grid_resolution` cells along its longer side.
The field is driven by the input density: every pixel of the initial boundary
carries the density of the input region it lies in (weight divided by region
area, with weight 1 per region without weights), and these values move with the
same flow as the boundary. The boundary therefore moves outward next to regions
whose weight share exceeds their area share (for population, the dense
northeastern states) and inward next to the others. Without weights it deforms
toward regions of equal area, the common target of the cells with area control. Inside the
boundary the carried density is scaled to hold the total weight, and outside it
keeps the initial mean, so the boundary changes shape but keeps its initial
area. With area control the cells inside still match their targets.

The outlines of the input regions move with the flow too. Their areas give the
*mismatch*, the share of the map area that belongs to the wrong region:

$$D = \tfrac12 \sum_i \left| \frac{a_i}{\sum_j a_j} - \frac{w_i}{\sum_j w_j} \right|$$

with `a_i` the area of carried region `i` and `w_i` its weight. The boundary
stops once `D` has fallen by the share `0.85 * elasticity` of its value on the
input, or when it stops falling. A boundary takes one step per iteration and
needs more iterations the larger `elasticity` is; a run with too few of them
removes less. Once the boundary has stopped, the remaining iterations only
relax the generators. It gets vertices at most one grid cell apart, and the
flow is applied in substeps small enough to keep it one-to-one.

---

## Flow Pre-morph and Generator Anchor

`create_voronoi_cartogram(..., premorph=True)` first morphs the regions with
the flow cartogram (`carto_flow.flow_cartogram.create_flow_cartogram`) by the same weights,
then runs the Voronoi relaxation on the morphed regions: the generators start
at the morphed centroids, and the boundary (`"union"` by default) is the union
of the morphed regions. The flow cartogram has already given each region about
its target area, so the outline and the arrangement of the regions are those of
a density-equalizing map, and the relaxation only has to make the cells convex
and their areas exact; it usually needs far fewer iterations than on the
original outline. Without weights the morph equalizes the region areas. A
`MorphOptions` can be passed instead of `True`. Morphed rings that are not
valid polygons are repaired with `make_valid`, keeping only the polygonal
parts. The outline is rigid unless `elasticity` is above 0.

**Cells and region shapes.** A cell takes its region's area and, approximately,
its position, not its outline. It is built from one generator and is convex
before it is clipped to the boundary, so it does not follow a region that is
thin, bent or in several parts, such as a peninsula or a chain of islands. The
pre-morph can make regions thinner than they are in the input, and part of such a
morphed region then belongs to the cells of its neighbors. A higher
`generator_anchor` keeps cells closer to the morphed positions but does not make
them follow thin shapes. Where outlines matter, use the flow cartogram.

On the sphere (`projection="sphere"`) the flow cartogram runs on the sphere, and
`VoronoiOptions.generator_anchor` is the anchor described below; `boundary="bbox"`
(the whole earth) and a polygon are not changed by the morph.

On the sphere the cells are bounded by great circles, and every iteration has two steps. The factor of each generator
(the sphere counterpart of the power offset) is solved for with a damped Newton method on the exact cells, until every
cell holds its target area within 0.01 %. Then each generator moves to the middle of its cell, the direction of the
integral of the unit vector over the part of the cell on the land. Both are exact, so a small change of the input makes
a small change of each step. The relaxation itself can still amplify a difference over the iterations: where two
arrangements of the cells are both stable, a small change can decide between them.

On the sphere, a longitude and latitude edge of the input or of a boundary
polygon that is longer than 1 degree is the shortest path between its end points
(see [long edges](../how-to/global-data.md#long-edges-in-longitude-and-latitude)).

**A result as input.** A cartogram result can be passed in place of the GeoDataFrame, for example
`create_voronoi_cartogram(flow, weights="pop_est")` for the result `flow` of
`create_flow_cartogram`. It stands for `flow.to_geodataframe()`. With
`projection="auto"` the run continues in the coordinates the result was computed
in, and on the sphere it follows the shortest paths between the points of the
flow cartogram, which the straight lines of the exported polygons only
approximate; with another `projection` the exported polygons are used. Without
`landmarks=`, the landmarks of the result are placed in the cells, from the
positions the result gave them; `landmarks={}` leaves them out. No anchor
is applied unless `VoronoiOptions.generator_anchor` is set: with
`generator_anchor=0.25`, passing a flow result in the plane gives the same cells
as `premorph` with the options of that flow. Self-intersecting regions of a
result raise the same error as in a GeoDataFrame; pass
`flow.to_geodataframe(repair=True)` to repair them first.

**Why an anchor.** Plain Lloyd relaxation moves every generator to the centroid
of its cell, which makes cells compact but does not keep them where they
started. A power cell is convex, so a large cell cannot cover a concave region
or a narrow part of the outline; a neighboring generator then owns that part,
moves toward its centroid and takes it over. In the US population cartogram,
Texas' morphed region reaches south along the Gulf coast to the Mexican border.
In the first iterations the offsets have not grown yet, so Texas' cell is far
smaller than its target while Louisiana's is larger than its own and includes
south Texas, so that Louisiana's generator moves into south
Texas. Once the offsets have caught up, the cells form a centroidal power
diagram and stay that way: Louisiana's cell sits on the Texas coast.

**Anchor.** With `VoronoiOptions(generator_anchor=a)`, $a \in [0, 1]$, each step
moves a generator toward $(1 - a)\,\mathbf{c}_i + a\,\mathbf{s}_i$, so the
generators settle between the centroids of their cells and their starting
positions. The power offsets still give every cell its target area, because a
power diagram can realize any target areas for any generator positions; the
anchor only trades cell compactness for staying close to the starting layout.
`a = 0` is plain Lloyd relaxation, `a = 1` keeps the generators at their
starting positions. With `premorph` and `area_control=True`, `generator_anchor=None` (the default)
uses `a = 0.25`; otherwise it uses 0, the plain relaxation. Plain cells have no anchor by default: relaxation is all
that spaces them evenly, and an anchor stops it short, leaving cells of uneven sizes. With an
elastic outline the starting positions are moved with the boundary flow.

The anchor keeps regions near their morphed locations at the cost of less
compact cells, with generators further from their cell centroids. On the
original, fixed outline the cells have to move far from the original centroids
to reach their areas, and an anchor there makes cells less compact without
keeping regions closer to their original locations.

The anchor holds generators near their starting positions, so it suits input
whose region centroids are already a good layout: a `premorph`, or a geometry
the user morphed beforehand. When a weighted run misses `area_error_tol`, the
warning names the anchor if one is active.

**Split cells.** A power cell is convex before it is clipped to the outline. A
convex cell that straddles a bay, a lake or a narrow neck of a non-convex
outline is cut into two or more parts, and small islands become separate
parts of the cell that owns them. The areas stay exact (the area of a cell is
the sum of its parts), but a region can appear in more than one piece. This is
more frequent with `premorph`, whose morphed outline has narrow necks and
bays. To reduce it, simplify
the outline (`simplify_tol`), choose a more compact outline (`boundary="convex_hull"`,
`"bbox"` or `"circle"`), or use `elasticity`.

---

## Limitations

**Fixed topology order.** Voronoi cells are assigned to generators by position;
if two generators cross, their cell assignments may swap unexpectedly.
`analyze_topology()` detects this, and on unweighted maps the
[topology repair](voronoi-cartogram-contiguity.md) fixes it.

**Boundary artifacts.** The outer boundary is treated as hard walls. Peripheral
generators may cluster near the boundary if their target area is large compared
to available boundary-adjacent space. An elastic outline (`elasticity`) mitigates this.

**Grid resolution.** `grid_resolution` affects the elastic outline only; memory and time grow quadratically with it.
Values of 300-512 are typical.

## Landmarks

With `landmarks=`, a dict of named GeoDataFrames, points are placed in the cells after the run. A point of a region ends in the cell of that region.
The position is approximate: region and cell have different shapes, and cells do not keep the borders between regions,
so two points close to each other on both sides of a border can end far apart.

A cell has no vertex that corresponds to a place on the outline of its region. Both outlines are walked
counterclockwise at the same share of their length, from the start at which the two, centered and scaled to the same
area, lie closest to each other; starts that turn the outline by more than 10 degrees are left out, so that north stays
north. The region and the cell are then each mapped onto the unit disk, and a point goes through the first map and back
through the second (the maps have mean value weights and a convex boundary and do not fold, Floater 2003).

Only the largest part of a region takes part; a point on another part is placed like the nearest point of the largest
part. A point outside all regions stays where it is.
