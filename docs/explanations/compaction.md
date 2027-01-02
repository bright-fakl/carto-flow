# How Compaction Works

## What compaction does

Regions on administrative maps often have awkward shapes: long coasts, thin panhandles, narrow strips
squeezed between neighbors. [`compact_coverage`](../reference/compaction/api.md) makes the regions
rounder. Every region keeps its area, and neighbors keep sharing their borders, so no gaps or
overlaps appear.

How round a region is can be measured with the *compactness* $4\pi \cdot \text{area} /
\text{perimeter}^2$. It is 1 for a disk and smaller for every other shape: a long thin rectangle
is close to 0. Among all shapes with a given area, the disk has the shortest perimeter. Making a
region rounder is therefore the same as making its perimeter shorter.

Compaction changes shapes only. Sizing regions by data is the task of a cartogram. Compaction can be
applied to a map as it is, or to the result of a cartogram.

```python
from carto_flow import compact_coverage

compacted = compact_coverage(states, strength=0.3).to_geodataframe()
```

## The idea: soap bubbles

A soap film pulls itself as short as it can. A cluster of soap bubbles settles into rounded cells:
the walls between cells are smooth, a wall between two equal cells is straight, and three walls
meet at 120 degrees. The air in each bubble keeps its volume while the film shortens.

Compaction treats the borders and coasts of a map as such films, and the regions as bubbles that
hold a fixed area. The films pull the boundaries shorter. Two counter-forces keep the result
recognizable:

- every point of the map is pulled back toward where it was in the input, and
- the coast is pulled back toward the original outline, and toward the parts of the outline that no land covers any
  more, such as the tip of an arm that was drawn in.

How strongly the films win over these pulls is set by `strength` and `coast_pull`.

Soap films also behave in a way that a map cannot follow directly. When a wall between two bubbles
shrinks to nothing, the bubbles on both sides of it separate and two other bubbles touch. A map has
to do the same: a short border between two regions disappears, and the regions at its ends become
neighbors ([Changes of neighbors](#changes-of-neighbors)).

## The steps

1. **Mesh.** The borders become a mesh of points that neighboring regions share
   ([The mesh](#the-mesh)).
2. **Energy.** One number says how far a placement of the points is from the goal
   ([The energy](#the-energy)).
3. **Descent.** The points move so that the energy falls while the areas stay fixed
   ([Keeping the areas](#keeping-the-areas)).
4. **Changes of neighbors.** Borders that have become very short are released, and thin arms
   whose walls have met are cut ([Changes of neighbors](#changes-of-neighbors)).
5. **Continuation.** Steps 3 and 4 run five times, with the settings moving gradually from the
   input to the requested values ([Continuation](#continuation)).
6. **Islands.** Small detached parts are placed back ([Small detached parts](#small-detached-parts)).

Source: [compaction/api.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/api.py),
[compaction/mesh.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/mesh.py),
[compaction/problem.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/problem.py),
[compaction/solver.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/solver.py),
[compaction/surgery.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/surgery.py),
[compaction/engine.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/engine.py),
[compaction/islands.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/islands.py),
[compaction/merge.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/merge.py),
[compaction/removal.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/compaction/removal.py)

### Terms used on this page

| Term | Meaning |
|---|---|
| **Coverage** | Polygons that do not overlap and whose neighbors share their borders exactly. |
| **Border** | A line between two regions. |
| **Coast** | A line with a region on one side and open water on the other. |
| **Landmass** | The regions, or parts of regions, that are connected in the input. |
| **Junction** | A point where three or more regions meet, or where a border meets the coast. |
| **Arc** | A border or coast that runs from junction to junction. |
| **Vertex** | A point of the mesh. Several regions can use the same vertex. |
| **Part** | One polygon of a region. A region with islands has several parts. |
| **Target area** | The area that a region must have after compaction. |
| **Energy** | A number that measures how far a placement is from the goal. Lower is better. |
| **Release** | Removing a very short border, so that its two regions part and the regions at its ends meet. |
| **Thin arm** | A narrow part of a region that sticks out, such as a panhandle. |
| **Zip** | Cutting a thin arm whose two walls have nearly met. |

## The mesh

A polygon coverage stores every region separately, so a border between two neighbors appears twice,
once in each polygon. If the two copies moved separately, a gap or an overlap would open between the
regions. The mesh stores every point once. Each region is a list of vertex numbers, and two
neighbors that share a border use the same vertex numbers for it. Moving a vertex moves every
border through it, so neighbors cannot separate or overlap.

The mesh is built in four steps:

1. **Near points.** Borders that two neighbors store identically are left as they are. Where they do not, points
   closer than a tolerance become one vertex: two ten-millionths of the map extent, or 1 m on the sphere. All points of
   such a group are within the tolerance of each other, and two points of one region are joined only along an edge of
   that region, so the walls of a needle stay apart.
2. **T-junctions.** Where a vertex of one region lies on an unshared edge of another, the other region gets the vertex
   too, so that both describe the shared border with the same vertices.
3. **Detached parts.** Small parts without a border are taken out of the mesh
   ([Small detached parts](#small-detached-parts)).
4. **Resampling.** Every arc is divided into equal pieces. Junctions stay where they are.

The length of a piece, the *mesh spacing*, is 1/20 of the square root of the mean region area. For a
mean area of 10,000 km² the square root is 100 km, the spacing is 5 km, and a border of 60 km gets
13 vertices. The vertex count of the output therefore depends on the length of the boundaries, not on the input: detailed coastlines get fewer vertices, coarse straight borders get more. Detail finer than the spacing is lost. Small rings get a finer spacing, so that each has about 24 vertices or more, here and whenever the arcs are divided again. A piece
that would cross another one, as at the two sides of a narrow inlet, or turn a small ring inside out, is split into shorter ones; the other pieces
keep the spacing. The split pieces serve the input outline: after the first step of the continuation has smoothed it,
these arcs are divided evenly again.

A crossing test does not notice a piece that passes over a whole feature, such as a chord across the
mouth of a bay that holds a small island. An arc is therefore also divided further wherever a piece
would get an outline that is not connected to it, or the coast of another landmass, onto its other
side. The same holds when the arcs are divided again after a change of neighbors, and a change of
neighbors that would move an outline to the other side is not made.

## The energy

The energy is one number that is low when the regions are round and the map is still close to the
input. It has four terms:

$$
E = (1 - s)\,E_\text{position} + s\,E_\text{tension} + \mu\,(E_\text{coast} + E_\text{lost})
$$

| Term | Meaning |
|------|---------|
| $E_\text{tension}$ | Total boundary length, relative to the total circumference of disks with the target areas |
| $E_\text{position}$ | Average squared distance of the vertices from their original positions |
| $E_\text{coast}$ | Squared distance of the coast from the original outline, integrated along the coast, relative to the total boundary length |
| $E_\text{lost}$ | Squared distance of the uncovered parts of the original outline from the coast, integrated along the outline, relative to the total boundary length |

The weight $s$ is `strength`. The weight $\mu$ of the coast follows from `coast_pull`, $c$, between 0 and 1:

$$
\mu = 2 \pi^2 \, \frac{c}{1 - c}
$$

With this weight, $c$ is about the share of a broad coastal bulge, about half as wide as the region, that survives at
`strength=1`. The share depends on the width of the feature: on a round region with $n$ waves around its outline it
is at least about $1 / (1 + \pi (n^2 - 1) / (2 \mu))$, so broader features survive more and narrower ones less. At a
lower `strength` more survives.
 The squared distances are divided by a target
area (of the regions at the vertex, or of the region of the coast), so that the weights do not depend on the
units of the map.

Each term does one job:

- **Tension** shortens boundaries. It is the force that makes regions round.
- **Position** keeps vertices near where they were, so that the map stays recognizable.
- **Coast** keeps the outline of the map near the input. A point on the coast is pulled to the
  nearest point of the original outline, not to its own original position, so it can slide along
  the outline at no cost.
- **Lost land** keeps arms, peninsulas and tips. It pulls the coast toward the places of the original outline that
  are now in open water.

The coast term is the integral of the squared distance along the whole coast:

$$
E_\text{coast} = \frac{1}{L} \sum_{\text{coast edges } e} \frac{\ell_e}{T_e} \cdot \frac{d_a^2 + 4 d_m^2 + d_b^2}{6}
$$

Here $\ell_e$ is the length of the edge, $T_e$ the target area of its region, $d_a$, $d_m$ and $d_b$ the
distances from the original outline at its start, middle and end (Simpson's rule), and $L$ the total length of
all boundaries of the mesh. An edge longer than 1.5 mesh spacings is measured in several such stretches. The lines between the vertices count as much as the vertices themselves. Moving
vertices along the coast therefore does not lower the term while a long straight line between them stays away
from the outline, for example across a bay.

The coast term alone hardly notices an arm that is drawn in: the new coast across the base of the arm lies close to
the walls of the arm in the original outline. The term of lost land measures in the other direction, from the
original outline to the coast:

$$
E_\text{lost} = \frac{1}{L} \sum_{\text{original segments } o} \frac{\ell_o}{A_o} \cdot
\frac{\delta_a^2 + 4 \delta_m^2 + \delta_b^2}{6}
$$

The segments $o$ are those of the original outline, $\ell_o$ is the length of a segment and $A_o$ the area of its
region, the larger of the input and the target area. $\delta$ is the distance of a point from the land: zero if land
covers the point, and else the distance to the nearest coast. It is measured at the start, middle and end of each
segment.

- A point that lies inside land costs nothing. A bay that compaction fills therefore stays filled.
- A point of the outline counts only with the land and the coast of its own landmass. The regions of one landmass can
  trade borders and take over each other's land at no cost, but another landmass neither covers lost land nor is
  pulled toward it.
- The distance is zero on the coast, so the term changes continuously when the coast moves past a point.
- Small detached parts that are not in the mesh ([Small detached parts](#small-detached-parts)) have no points.

$\mu$ is the weight of both coast terms.

For example, a region with a target area of 10,000 km² has a disk circumference of
$2\sqrt{\pi \cdot 10000} = 354.5$ km. Three such regions drawn as separate disks have a total
boundary of 1063.5 km, which gives $E_\text{tension} = 1$.

With `strength=1` and `coast_pull=0` only tension acts, and the regions behave like soap bubbles in
a plane. With the default values the pull toward the original positions bends the walls away from
arcs, and the pull on the coast keeps the outline recognizable.

![Three squares without compaction, with increasing strength, and with a strong coast pull](../generated/diagrams/compaction_strength.png)

### Adhesion

Water on one side of a boundary and a region on the other is a coast. A border has a region on both
sides. The `adhesion` parameter sets how much a border costs compared with a coast, which decides
whether regions prefer to touch each other or the water.

In the tension term, a stretch of coast counts once. A shared border has two sides, one for each
region, and counts $c/2$ for each, so it costs $c$ in total. `adhesion` $a$ sets $c = 1 - 0.8\,a$.

| `adhesion` | A shared border costs | Effect |
|---|---|---|
| -1 | 1.8 stretches of coast | Shared borders are shorter and the coast longer. Water reaches further in between neighbors, and more borders become short enough to be released. |
| 0 (default) | as much as one stretch of coast | As between soap bubbles. |
| 1 | 0.2 stretches of coast | Shared borders are longer and the coast shorter. The map rounds into one lump. |

The cost has a physical limit. Where a border meets the coast, the cost of the border and the two
stretches of coast pull against each other and settle at a fixed angle between the two stretches of
coast: $2 \arccos(c/2)$, which is 120 degrees for $c = 1$. If a border costs 2 or more, no such
angle exists, and the water would cut in between the two regions along the whole border. If it costs
nothing, the coast would run straight past every border. This is why `adhesion` is limited to the
range from -1 to 1, which keeps the cost between 0.2 and 1.8.

Adhesion changes only the tension term, so its effect grows with `strength`.

![Two squares compacted with adhesion -1, 0 and 1](../generated/diagrams/compaction_adhesion.png)

### Coast floor

At high `strength` and low `coast_pull` a coastal region can lose almost all of its coast: tension pulls
the map into a round cluster of cells, and a region that borders many others can end in its middle with only
a short stretch of coast. `coast_floor` $q$, between 0 and 1, keeps a minimum coast for every region that has
coast in the input. The default 0 turns it off.

Let $f_i$ be the share of the input perimeter of region $i$ that is coast, measured on the joined borders (an edge
that no other region shares), and $T_i$ its target area. The
region keeps a coast of at least

$$
q \, f_i \, 2\sqrt{\pi T_i},
$$

the share $f_i$ of the circumference of a disk with its target area. A region whose input perimeter is half
coast keeps, at $q = 1$, half the circumference of a disk of its size as coast, and a quarter at $q = 0.5$.
Regions without coast in the input get no floor.

The floor is a one-sided restoring force. Let $C_i$ be the current coast length of region $i$: the length
of its boundary that it shares with no other region, plus the perimeter of its islands. While $C_i$ is below
the floor $F_i$, the energy contains the term

$$
\frac{s}{N}\,(F_i - C_i),
$$

with $s$ the strength and $N$ the normalization of the tension. Every unit of coast that is missing costs as
much as a unit of coast saves in the tension, so the coast of a region below its floor is pulled outward with
the same force with which tension pulls it in. A region at or above its floor feels nothing: the floor never
lengthens a coast beyond it, and below the floor the pull does not grow with the shortfall.

The floor is a soft target, not a constraint: where the coast of a region meets neighbors whose borders
pull hard, the region can stay somewhat below its floor. Coast that the floor keeps is coast that the region
cannot round off, so the regions it holds on the coast are less round. When the floor of a region starts to act, the releases of the following rounds can differ, so an
increase of $q$ can also change which regions are neighbors.

## Keeping the areas

The areas are constraints, not a term of the energy: the solver never trades area for a shorter
boundary. By default the target of each region is its input area. With `target_areas` the targets
are proportional to the given values and the total area is unchanged: for areas of 100 and 300 and
`target_areas=[1, 1]` the targets are 200 and 200. A region with islands gives the islands their
own area, and its meshed parts share the rest in proportion to their areas.

A target value of zero is allowed. The region then gets a target of a millionth of the mean target
and loses its [islands](#small-detached-parts). It shrinks as far as its borders allow and keeps a small remainder, usually a
few percent of the mean region area or less. Its outline in the input adds no vertices to the mesh. A region much larger than its neighbors may stay much
larger and make other regions miss their areas, which the area warning reports.


The solver works in two phases.

1. **Reach the areas.** Resampling changes the areas a little, and with `target_areas` the targets
   differ from the input on purpose. The solver first moves every polygon to its target in small
   steps. A polygon that cannot reach its target, for example because a neighbor blocks it, keeps
   the area it reached and holds that. Regions with a target value of zero cannot reach their target,
   so the steps go on and end by the errors of the other regions. If those stop falling, the regions
   with target zero are no longer asked to shrink, and the steps continue for the others.
2. **Descend.** The solver repeats the following until the energy stops falling:
    1. Compute the gradient of the energy: for every vertex, the direction in which the energy rises
       fastest.
    2. Adjust the opposite direction so that it does not change any area to first order. Moving a
       vertex changes the area of a polygon in proportion to the displacement across the line
       between the vertex's two neighbors in the ring. The direction is chosen so that these
       changes add up to zero for every polygon.
    3. Take a step in this direction. The step is limited to a fraction of the mesh spacing.
    4. Correct the small area error of the step with a few Newton iterations (a standard method that
       solves the linearized area conditions), until every area is within $10^{-7}$ of its target.
    5. Accept the step only if the energy fell, no area moved further from its target, no border that
       must stay became too short, and no boundaries cross. Otherwise halve the step and try again.
       After an accepted step the step size grows.

The descent ends when the energy no longer falls noticeably, when almost all vertices have stopped
moving, or after 2,000 iterations.

### No crossings

Boundaries must not cross, or the result is not a valid map. A step is accepted only if no vertex
moves toward a nearby boundary segment by as much as their distance. Vertices that would break this
are slowed down until the step is accepted. The test concerns relative displacement, so a narrow
part can still move as a whole. A vertex that is almost touching another boundary is held in place.
Other boundaries closer than 1/1000 of the mesh spacing, such as two coasts a fraction of a meter
apart on a map of the world, are tied to each other, so that the direction of the descent moves them
together.

## Changes of neighbors

Compaction cannot keep every neighbor relation. Tension shrinks some borders toward nothing, and it
pulls the two walls of a thin arm together. After every descent the mesh is therefore changed in
two ways, release and zip, and a new descent follows.

Both changes use the length scale $r\sqrt{A}$, where $A$ is a target area and $r$ is the parameter
`release` (default 0.05). A larger `release` makes the changes happen sooner.

### Borders held at the release length

A shared border that may be released ([Borders that are never released](#borders-that-are-never-released))
has a *release length* $l = r\sqrt{A}$, with $A$ the target area of the smaller of its two regions.
For a smaller region of 2,500 km² and the default $r$, $l$ is 2.5 km. A penalty in the energy grows as
the border gets shorter than $l$, and no step may make it shorter than $l/2$. Tension that pulls the
border together therefore holds it at about $l$ until the descent ends.

### Release

A border shorter than $1.1\,l$ at the end of a descent is released. The two regions then part. If
the border ran between region C at one end and region D at the other, C and D now meet across a new
border of length $1.5\,l$ that crosses the old one at its middle at a right angle. At the coast,
open water reaches in instead of one of the two regions.

```text
          C                    C
        A | B       becomes  A --- B     A and B part; C and D meet along the line between them
          D                    D
```

### Zip

Tension can thin an arm of a region until its two walls meet. A vertex is *pinched* if another part
of the same boundary, across the region and not next to the vertex, is closer than $r\sqrt{A}/2$,
with $A$ the target area of the region. A run of pinched vertices that folds back on itself, with its
two ends close together, is a collapsed arm. Its tip is the vertex of the run farthest from the
middle of its two ends.

The arm is zipped from the tip: the boundary along both walls is replaced by a straight chord between
the two end points, and the sliver of land between the old boundary and the chord goes to the neighbor
on that side, or to water. Because the walls have nearly met, the sliver has almost no area. The
region keeps its area elsewhere, because the areas are constraints.

A zip is made only if it does not raise the energy. It shortens the boundary, which lowers the tension term, and
it moves the coast back, which raises the two coast terms where the original outline reaches along the arm
([The energy](#the-energy)). An arm that the pull of the coast holds is therefore kept, as a thin strip, and is
tested again in later rounds. With `coast_pull=0` every collapsed arm is zipped.

An arm whose walls are still apart is not cut, however thin the input draws it: tension has to pull
the walls together first. A gentle setting therefore keeps the panhandles of the input.

### Merge

With `merge_parts`, two parts of one region that touch become one, as two soap bubbles of the same
gas do. Parts of different regions never merge.

Two parts touch where their coasts are closer than the contact distance, with nothing between them:

| `merge_parts` | Contact distance |
| --- | --- |
| `False` (default) | no merging |
| `True` | $0.025\sqrt{A}$ |
| a number `c` with $0 < c < 1$ | $c\sqrt{A}$, relative to the region, like `release` |
| a text such as `"10 km"` or `"500 m"` | that distance, the same for every region |

A distance with a unit needs coordinates with a unit of length, that is a projected coordinate
system or `projection="sphere"`. The default, $0.025\sqrt{A}$, is the width at which an arm counts
as collapsed at the default `release`: a merge is then the reverse of a zip. Parts that close in the
input merge before the first step, because the descent can move them apart; others merge when the
descent brings their coasts that close.

A stretch of coast at the contact is removed from both parts, at least $1.5\,r\sqrt{A}$ of it where
the coasts go on that far, whatever the contact distance, and the four ends are joined by two edges. No point moves and none is
added. The descent that follows shapes the merged part, under the same pulls as any other coast.
A merge is made only if the added area is water, the neck that it leaves is at least $r\sqrt{A}/2$
wide (narrower, it would count as a collapsed arm) and the energy does not rise. The two new edges are
about as long as the gap is wide, twice, so parts whose gap is larger than the removed stretch
usually stay apart. A larger contact distance therefore adds few merges between meshed parts.

The merged part counts as one [landmass](#terms-used-on-this-page) for the pull of lost land. Parts
do not separate again. A part does not merge with itself: where the same two parts come close in a
second place, a narrow inlet or a lake remains.

A part below the [floor](#small-detached-parts), or island, has no mesh of its own to join. Parts
at or above the floor merge on the mesh as described above; islands are handled on the input outlines. At the
start, the order is:

1. **Large parts that touch merge**, from the nearest contact on, until there is none left to merge.
2. **Islands near their land are absorbed.** An island within the contact distance of a meshed part
   of its region, with only water on the shortest line between them, stops being an island: it is
   not drawn any more, and the meshed parts take its area. It does not lead to farther islands.
3. **The remaining islands of a region join each other**, from the nearest pair on, and only where
   two are not yet connected, so a chain stays a chain. As for large parts, the facing stretches of
   the two coasts are taken and their ends connected. A band along the shortest line makes the
   bridge at least $r\sqrt{A}/2$ wide. A bridge that would touch other land is not made. What the
   bridges connect becomes one shape, which is treated by its size like any part: meshed from the floor
   on, otherwise one island.

The neck of a merge on the mesh needs a width of $r\sqrt{A}/2$, with $A$ the area of the region, while
the floor uses the mean region area. In a region much larger than the mean, parts just above the floor
can be too narrow to merge.

The region keeps its area. A joined group below the floor is an island of the size of the joined
shape, so it keeps the water that the bridges added, and the meshed parts give up that much. The
width is relative to the region, so specks of a large region become much wider than they were.

An island that comes close to its land during the compaction is absorbed under the same condition.
There is no energy test for islands, and no limit on the absorption but the contact distance. On the
sphere, islands are joined where they are compacted together: a chain of islands that reaches larger
land is; islands that are close only to each other stay separate.

### Order and rounds

The releases of a round are applied from the shortest border (relative to $l$) to the longest, then
the zips and then the merges. A change that touches a vertex that an earlier change of the round has moved waits for the
next round. After the changes, every arc is divided again into equal pieces, and the next round
starts with a descent. The rounds end when no change is pending, when no pending change could be
applied, or after 60 rounds.

### Borders that are never released

- The last land connection between two regions, a border with coast at both ends, unless
  `allow_split=True`.
- Borders that are not between two different regions, or whose ends are not plain junctions of three
  phases (regions or water).
- Borders whose release would open water that is enclosed by land.
- Borders whose release would make two parts of one region meet, or would undo an earlier release.
- Borders where the change would produce an invalid polygon.

A border that must stay is kept from vanishing: a penalty in the energy grows as it gets shorter
than a tenth of the square root of its target area, and a step that makes it much shorter is
rejected.

## Continuation

The requested parameters are not applied at once. The run passes through five steps, $t$ = 0.2,
0.4, 0.6, 0.8 and 1. Step $t$ uses the strength $t \cdot s$ and the border cost
$1 - 0.8\,t\,a$, with $s$ the requested `strength` and $a$ the requested `adhesion`. Each step runs
rounds of descent and changes of neighbors until no change is pending, and the next step starts
from its result. `coast_pull`, `release`, `coast_floor` and the target areas are the same in every step.

The shape therefore moves toward the result in small steps, and each release or zip is decided on a
shape that is close to the balance of its step. Releases happen in the order in which tension
shortens the borders. Borders that are protected, and earlier releases that may not be undone, stay
so over all steps.

## Small detached parts

A part of a region is detached if it shares no border with another region. The largest part of a region and
parts that share a border are always meshed. A detached part is meshed, and compacted like any other land,
if its area is at least the floor

$$
\left(\frac{r}{2}\right)^2 \bar{A},
$$

with $r$ the `release` and $\bar{A}$ the mean target area of the regions: the area of a square as wide as
a collapsed arm in a region of mean size, 0.0625% of it at the default `release`. The floor is one value
for the whole map.

A detached part below the floor is an island. Islands are not in the mesh and keep their shape. After the
descent each island moves with the mesh vertex whose original position is nearest to it. If it is then
closer to other land than it was in the input (or than a small fraction of the typical region size, if that
is less), it moves to the nearest position that keeps that distance. An island that finds no such position
stays where the vertex took it. With `merge_parts`, an island that touches its own region merges with it
([Merge](#merge)).

A meshed part keeps at least about 24 vertices per ring, so a small one is rounded and loses its detail.
The run time and memory grow with the number of meshed parts; a warning says when the detached parts
besides one per region outnumber the regions.

### Removing small parts

`min_part_area` removes detached parts below a limit, once, before the first descent. With `merge_parts`,
parts merge and islands join first, and what they form counts with its whole area. The region keeps its
area, which the remaining parts take, and the largest part of a region is never removed.

| `min_part_area` | Limit |
| --- | --- |
| `None` (default) | nothing is removed |
| a number `c` with $0 < c < 1$ | $cA$, relative to the target area of the region |
| a text such as `"100 km2"` or `"500 m2"` | that area, the same for every region |

The limit is independent of the floor: parts below a limit that is smaller than the floor are removed too,
and parts between the floor and a larger limit are removed instead of meshed. An area with a unit needs
coordinates with a unit of length. On the sphere, a region keeps its largest part on each group of
landmasses that are compacted together.

## Positions inside regions

Compaction moves borders. Landmarks (`landmarks=`, named sets of points such as cities) and rows that are polygons
collapsed to a point are not part of the mesh, so their positions in the result are derived from the
borders afterwards. These positions are approximate.

Each part of a region is mapped onto the unit disk twice, from its input outline and from its output
outline. The original positions of the mesh vertices say which places of the two outlines
correspond, so corresponding places get the same position on the circle. A point is taken through the
first map and back through the second. Both maps are piecewise linear on a triangulation, with mean
value weights and a convex boundary, so they do not fold (Floater 2003) and a point inside a region
stays inside it. A part with holes, such as a country around an enclave, is first cut from each hole
to its outer border.

Points on an island move with the island, and points of a removed part like the nearest vertex. A point outside all regions moves like the nearest mesh
vertex. Where large area changes leave a region too distorted for the maps, its points also move like
the nearest vertex and are then placed just inside the region; their positions are rough there.

## Parameters

All parameters after `strength` are keyword-only:
`compact_coverage(gdf, strength, *, coast_pull, ...)`.

| Parameter | Effect |
|---|---|
| `strength` ($s$, default 0.3) | Weight of tension against the pull to the original positions. Small values change the map little; at 1 only tension and the coast pull act. |
| `coast_pull` ($c$, default 0.6) | At least 0 and less than 1. Pull of the coast toward the original outline and toward land that was lost: about the share of a coastal bulge half as wide as the region that survives at `strength=1`. 0 lets the coast move as freely as borders. |
| `adhesion` ($a$, default 0) | From -1 to 1. Cost of a shared border relative to coast, $1 - 0.8\,a$. Negative values part neighbors along the coast, positive values round the map into one lump. Its effect grows with `strength`. |
| `release` ($r$, default 0.05) | From 0.01 to 0.2. A border is released when tension has shortened it to $r\sqrt{A}$, and a thin arm whose walls are closer than $r\sqrt{A}/2$ can be zipped. Larger values cut links sooner. |
| `coast_floor` ($q$, default 0) | From 0 to 1. Every region with coast in the input keeps a coast of at least $q$ times its input share of coast times the circumference of a disk of its target area. 0 turns it off. A soft target. |
| `allow_split` (default `False`) | Allows the last land connection between two regions to be released. |
| `merge_parts` (default `False`) | Merges parts of one region that touch: `True`, a fraction of $\sqrt{A}$ or a distance ([Merge](#merge)). |
| `min_part_area` (default `None`) | Removes detached parts below a limit: a fraction of the region's area or an area ([Removing small parts](#removing-small-parts)). |
| `landmarks` | Points that move with the map. See [Positions inside regions](#positions-inside-regions). |
| `target_areas` | Areas proportional to the given values instead of the input areas, or, for a flow cartogram result, instead of the values of its value column ([Flow cartogram results](#flow-cartogram-results)). For areas that are already close, such as the remaining errors of a flow cartogram. Larger differences distort the shapes and change neighbors, because compaction has no mechanism that distributes area change over the whole map as a cartogram does. A change of more than a factor of 1.5 for a region gives a warning. |

## Flow cartogram results

A flow cartogram matches its target areas within a tolerance. When its result, or a `CartogramWorkflow` whose last
result it is, is passed to `compact_coverage` without `target_areas`, the areas are made proportional to the values
of its value column, so the compaction also removes what is left of the area errors. The total area is that of the
result. `target_areas` replaces these values. To keep the areas that the flow cartogram reached, pass
`result.to_geodataframe()`.

The reached areas are also kept for a workflow that was not morphed, for a result without a value column of finite,
non-negative numbers, and, with a warning, for a result on the sphere that has a value of zero.

## Limits

- A large contact distance makes compaction with `merge_parts` slower, several times on maps with
  many islands and inlets, because every pair of coasts within it is tried after every descent.
- With `merge_parts`, the contact is measured between the coasts of the mesh, which are
  resampled: a strait that is only a little narrower than the contact distance can be a little wider
  in the mesh. On the sphere, landmasses with parts that touch in the input are compacted together;
  parts on other landmasses do not merge.
- The input should be a clean coverage. Copies of a border that differ by less than the tolerance of the mesh are
  joined, and so is a strait or a gap narrower than it. Copies that differ by more are treated as separate coasts.
- The method is meant for maps of the size of countries or states. A map with many regions is likely slow to
  compute, because the run time grows faster than linearly with the number of regions (see
  [Compaction performance](../performance/compaction.ipynb)).
- At `strength=1` with a low `coast_pull` the regions rearrange like a foam: several arrangements
  have nearly the same energy, and small differences in the input or the parameters can select
  another one. A region in the middle of the input can end without coast; `coast_floor` keeps coast for regions that
  have coast in the input.
- A zip at the coast can enclose a speck of water smaller than a mesh cell, and can change the area
  of a region slightly.
- A region that misses its target area by more than 1 % is reported in a warning.
- Very large changes of target areas can open small holes.
- Which links are cut can change between parameter values (`release`, `strength`), because the topology is the
  result of a minimization. The set cut at a larger `release` is not always a superset of the set cut at a
  smaller one.
