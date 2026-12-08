# How Compaction Works

## Overview

Administrative maps have irregular regions: long coasts, thin panhandles, narrow strips between
neighbors. A region is *compact* when it is close to a disk. A common measure is
$4\pi \cdot \text{area} / \text{perimeter}^2$, which is 1 for a disk and smaller for every other shape.

[`compact_coverage`](../reference/compaction/api.md) makes the regions of a polygon coverage rounder
while each region keeps its area. It changes shapes only. Sizing regions by data is the task of a
cartogram; compaction can be applied to a map as it is or to the result of a cartogram.

The idea comes from soap bubbles. A soap film pulls itself short, and a cluster of bubbles settles
into rounded cells with walls that are shared between neighbors. The function treats the borders and
coasts of the map as such films. It moves them to make the total boundary length shorter, with two
counter-forces that keep the result recognizable (a pull of every point toward its original position
and a pull of the coast toward the original outline) and one rule that is never broken: every region
keeps its area. Neighbors keep sharing their borders, so no gaps or overlaps open.

The method has five stages:

1. **Mesh.** The borders become a mesh of vertices that neighboring regions share
   ([below](#the-mesh)).
2. **Energy.** One number says how far a placement of the vertices is from the goal
   ([below](#what-is-minimized)).
3. **Minimization.** The vertices move so that the energy falls while the areas stay at their
   targets ([below](#areas-and-the-minimization)).
4. **Changes of neighbors.** When a border has become very short or a region has a thin arm, the
   mesh is changed, and the minimization continues ([below](#changes-of-neighbors)).
5. **Islands.** Small detached parts are placed back ([below](#small-detached-parts)).

Source: [compaction/api.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/api.py),
[compaction/mesh.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/mesh.py),
[compaction/problem.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/problem.py),
[compaction/solver.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/solver.py),
[compaction/surgery.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/surgery.py),
[compaction/engine.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/engine.py),
[compaction/islands.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/islands.py)

```python
from carto_flow import compact_coverage

compacted = compact_coverage(states, strength=0.3)
```

### Terms used on this page

| Term | Meaning |
|---|---|
| **Coverage** | Polygons that do not overlap and whose neighbors share their borders exactly. |
| **Vertex** | A point of the mesh. Several regions can use the same vertex. |
| **Ring** | A closed loop of vertices: the outline of a polygon, or of a hole in it. |
| **Part** | One polygon of a region. A region with islands has several parts. |
| **Border** | A line between two regions. |
| **Coast** | A line with a region on one side and open water on the other. |
| **Arc** | A border or coast that runs from junction to junction. |
| **Junction** | A vertex where three or more regions meet, or where a border meets the coast. |
| **Mesh spacing** | The target distance between neighboring vertices on an arc. |
| **Target area** | The area that a region must have after compaction. |
| **Energy** | A number that measures how far a placement is from the goal. Lower is better. |
| **Anchor** | The original position of a vertex. |
| **Release** | Removing a very short border, so that the two regions part and the regions at its ends meet. |
| **Thin arm** | A narrow part of a region that sticks out, such as a panhandle. |

## The mesh

A polygon coverage stores every region separately, so a border between two neighbors appears twice,
once in each polygon. If the two copies moved separately, a gap or an overlap would open between the
regions. The mesh stores every point once. Each region is a list of vertex numbers, and two
neighbors that share a border use the same vertex numbers for it. Moving a vertex moves every
border through it, so neighbors cannot separate or overlap.

The mesh is built in four steps:

1. **Snap.** Coordinates closer than $10^{-7}$ of the map extent become one vertex.
2. **T-junctions.** Where a vertex of one region lies on a segment of another, the other region
   gets the vertex too, so that both describe the shared border with the same vertices.
3. **Detached parts.** Small parts without a border are removed from the mesh
   ([below](#small-detached-parts)).
4. **Resampling.** Every arc is divided into equal pieces at the mesh spacing. Junctions stay where
   they are.

The mesh spacing is 1/20 of the square root of the mean region area. For a mean area of
10,000 km² the square root is 100 km and the spacing 5 km, so a border of 60 km has 13 vertices.
Detail finer than the spacing is lost. Rings that are small compared with the spacing get a finer
one, so that each keeps about 24 vertices. Where the straight pieces of an arc would cross another
arc, the spacing of that arc is halved until they do not (at most 12 times).

Two squares of area 100 side by side give three arcs: the shared border of length 10, with 21
vertices at a spacing of $0.05 \cdot \sqrt{100} = 0.5$, and two coasts of length 30 with 61
vertices each.

## What is minimized

The vertex positions minimize

$$
E = (1 - s)\,E_\text{position} + s\,E_\text{tension} + \mu\,E_\text{coast}
$$

subject to one area constraint for every polygon.

| Term | Meaning |
|------|---------|
| $E_\text{tension}$ | Total boundary length, divided by the total circumference of disks with the target areas |
| $E_\text{position}$ | Mean over the vertices of the squared distance from the original position, divided by the target area at the vertex |
| $E_\text{coast}$ | Mean over the vertices of the squared distance from the original outline, divided by the target area at the vertex; zero for vertices that are not on the coast |

The weight $s$ is `strength` and $\mu$ is `coast_weight`. Dividing by an area makes every term
dimensionless, so the weights do not depend on the units of the map. The "target area at the
vertex" is the mean of the target areas of the regions that use the vertex.

For example, take a region with a target area of 10,000 km². A disk with this area has a
circumference of $2\sqrt{\pi \cdot 10000} = 354.5$ km. If three such regions were disks that do not
touch, their total boundary would be 1063.5 km and $E_\text{tension}$ would be 1. A vertex that has
moved 10 km from its original position adds $10^2 / 10000 = 0.01$ to the sum that the mean of
$E_\text{position}$ is taken over.

Each term does one job:

- **Tension** shortens boundaries. It is the force that makes regions round.
- **Position** keeps vertices near where they were, so that the map stays recognizable and a region
  does not drift to a different place.
- **Coast** keeps the outline of the map near the input. A vertex on the coast is pulled to the nearest point
  of the original outline, not to its own original position, so it may slide along the outline at no cost.

Without the two pulls (`strength=1`, `coast_weight=0`) the regions behave like soap bubbles in a
plane: their walls are circular arcs, a wall between two equal regions is straight, and three walls
meet at angles of 120 degrees.

![Three squares without compaction, with increasing strength, and with a large coast weight](../generated/diagrams/compaction_strength.png)

With the default weights the pull toward the original positions bends the walls away from arcs, and
the pull on the coast keeps the outline of the map recognizable.

### Stickiness

A shared border is counted in the boundary length once for each of its two regions. `stickiness` $k$
sets how much each copy weighs: $(2 - k)/2$. A border therefore counts $2 - k$ times, and a stretch of
coast counts once.

| `stickiness` | A shared border costs | Effect |
|---|---|---|
| 1 (default) | as much as one stretch of coast | As between soap bubbles. |
| 0.5 | 1.5 stretches of coast | Shared borders shorten sooner and are released sooner. |
| 0 | two stretches of coast | Neighbors touch without clinging: the border costs as much as the two coasts it would turn into. |

![Two squares compacted with stickiness 1, 0.5 and 0](../generated/diagrams/compaction_stickiness.png)

## Areas and the minimization

The areas are constraints, not a term of the energy. By default the target of each region is its
input area. With `target_areas` the targets are proportional to the given values at an unchanged
total area: for areas of 100 and 300 and `target_areas=[1, 1]` the targets are 200 and 200. A region
with islands gives them their own area and its meshed parts share the rest in proportion to their
areas.

The minimization has two parts.

1. **Reach the areas.** The mesh after resampling does not have exactly the target areas, and with
   `target_areas` the targets differ on purpose. The solver first moves every polygon to its target
   in steps. Each step asks for a twentieth of the remaining area change at first; the share grows by
   half after a successful step and is halved after a failed one. A polygon that cannot reach its target, for example because a
   neighbor blocks it, keeps the area it reached and holds that.
2. **Descend.** The solver repeats:
    1. Compute the gradient of the energy: for every vertex the direction in which the energy rises
       fastest.
    2. Turn it into a direction in which neighboring vertices move alike and no area changes to first
       order. Moving a vertex changes the area of a polygon by half the vector between the vertex's
       two neighbors in the ring, turned by 90 degrees (from the shoelace formula for the area of a
       polygon), times the displacement. The direction is chosen so that these changes add up to zero
       for every polygon.
    3. Take a step against it of a size that starts at 0.1 spacings for a typical vertex and is at most 0.4 spacings for any vertex.
    4. Project the result back onto the target areas with a few Newton iterations (iterations that
       solve the linearized area constraints), until every area is within $10^{-7}$ of its target.
    5. Accept the step only if the energy fell, no area got further from its target, no border that must
       stay got too short, and no boundaries cross ([below](#no-crossings)). Otherwise halve the step
       and try again. After an accepted step the step size grows by 20 %.

The descent ends when the energy has stopped falling (over 30 accepted steps it fell by less than
0.2 % of the total fall), when 95 % of the vertices moved by less than a tenth of the spacing over
30 steps, after 600 iterations, or as soon as a border that may be released has become shorter than its
release length ([below](#changes-of-neighbors)).

### No crossings

A step is accepted only if no two parts of the boundary move toward each other by as much as their
distance. The test looks at every pair of a vertex and a boundary segment that are closer than twice
the spacing. If the displacement of the vertex differs from that of the ends of the segment by 0.9 of
their distance or more, the step is too large; the vertices involved are slowed down until it is
accepted. Borders therefore cannot cross. Because the test concerns the relative displacement, a
narrow part can still move as a whole. A vertex that is almost touching another boundary (closer than
1 % of the spacing) is held in place in the descent.

## Changes of neighbors

Compaction cannot keep every neighbor relation: some borders shrink to nothing, and some regions have
thin parts that rounding removes. The mesh is changed in two ways, after which the minimization
continues. The run ends when no change is pending, after two rounds in which no change could be applied, or
after 40 rounds.

### Short borders

A shared border is released when

- it is shorter than 1/20 of the square root of the target area of the smaller of its two regions
  (for a smaller region of 2,500 km², shorter than 2.5 km), and
- it is shorter than half of its length when the round began.

The two regions then part. Where the border ran between region C at one end and region D at the other, C and D
now meet across a new border that crosses the old one at a right angle. It has the release length, or less
if that would give an invalid mesh.
At the coast, open water reaches in instead of one of the two regions.

```text
          C                    C
        A | B       becomes  A --- B     A and B part; C and D meet along the line between them
          D                    D
```

### Thin arms

Where the boundary of a region folds back on itself within a short distance, the region has a thin
arm. The test takes every boundary point $p(s)$, with $s$ the distance along the boundary, and compares
the straight distance between the points at $s + l$ and $s - l$ with $l$:

- on a straight boundary the ratio is 1,
- at a corner of 120 degrees it is $2 \sin 60° = 1.73$,
- at the tip of an arm of width $w$ it is about $w/l$, because the two points lie on the two sides of the arm.

A point where the ratio is below 0.7 and is the smallest within $l/2$ along the boundary is a tip. The
length $l$ is half the square root of the target area of the region, and then 0.7 and 0.5 times that.
For a region of 10,000 km², $l = 50$ km, and an arm narrower than about 35 km at the tip is found. Only
regions that share a border with a neighbor are examined, so a region with no neighbors keeps its arms.

If a releasable border runs from the tip to the junction where the arm ends, it is released.
Otherwise the arm is **retracted**: the boundary at the tip is replaced by a straight chord between
the two points about $l/2$ along the boundary on either side (less where a junction comes sooner), and the sliver of land between the old
boundary and the chord goes to the neighbor on that side. If water lies on both sides of the arm, there is
no neighbor to give the land to, and the arm stays. The region keeps its area elsewhere, because
the areas are constraints.

The thin-arm test looks at the current shape and does not depend on `strength` or `stickiness`. With weak compaction
(a low `strength` or a high `coast_weight`), thin parts that the input already has, such as a
panhandle, are cut before tension has widened them, so a gentle setting can change more neighbors
than a moderate one. `cut_thin_arms=False` switches the test off: thin parts then stay as far as
tension leaves them thin, and neighbors change only where a border becomes very short.

### Borders that are never released

- The last land connection between two regions, a border with coast at both ends, unless
  `allow_split=True`.
- Borders that are not between two different regions, or whose ends are not plain junctions of three
  phases (regions or water).
- Borders whose release would open water that is enclosed by land.
- Borders whose release would make two parts of one region meet, or would undo an earlier release
  (the regions that parted would meet again and the regions that met would part).
- Borders where the change would produce an invalid polygon; they are protected from then on.

A border that must stay is kept from vanishing. Let $m$ be the smaller of its length at the start of
the round and a tenth of the square root of the target area at its vertices. A penalty in the energy
grows as the border gets shorter than $m$, and a step that makes it shorter than $m/2$ is rejected.
A region whose arms have been retracted 12 times is not retracted again (an attempt that fails counts as 4).

## Small detached parts

A part of a region that shares no border with another region, is not the largest part of its region,
and is smaller than 1 % of the area of its region is an island. Islands are not in the mesh and keep their shape. After the minimization each
island moves with the mesh vertex whose original position is nearest to it. If it is then closer to other land (another
region or another island) than $0.02\sqrt{\text{mean area}}$, or than it was in the input if that was less, it moves to the nearest
position, in steps of half that gap, up to 30 gaps away, that keeps the gap. Toward the land of its own region it keeps a
twentieth of the gap. An island that finds no position stays where the vertex took it.

## Parameters

| Parameter | Effect |
|---|---|
| `strength` ($s$, default 0.3) | Weight of tension against the pull to the original positions. At 0.05 the map changes little; at 1 only tension and the coast pull act. |
| `coast_weight` ($\mu$, default 30) | Pull of the coast toward the original outline. Large values keep coastline detail and limit compaction; 0 lets the coast move as freely as borders. |
| `stickiness` ($k$, default 1) | Cost of a shared border relative to coast, from 1 (as coast) to 0 (as two coasts). |
| `allow_split` (default `False`) | Allows the last land connection between two regions to be released. |
| `cut_thin_arms` (default `True`) | Cuts back thin arms ([above](#thin-arms)). |
| `target_areas` | Areas proportional to the given values instead of the input areas. For areas that are already close, such as the remaining errors of a flow cartogram. Larger differences distort the shapes and change neighbors, because compaction has no mechanism that distributes area change over the whole map as a cartogram does. A change of more than a factor of 1.5 for a region gives a warning. |

## Limits

- The input must be a clean coverage. Borders that do not match are treated as separate coasts.
- The method is meant for maps of the size of countries or states. Run time grows faster than linearly with
  the number of regions, and maps with hundreds of regions may stop at the maximum number of rounds while
  thin strips remain.
- A region that misses its target area by more than 1 % is reported in a warning.
- Very large changes of target areas can open small holes.
