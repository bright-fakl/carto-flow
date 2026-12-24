# Tile Layout Algorithm

## Overview

A tile map (also called a tilegram) replaces every region of a map by one or more identical tiles,
such as hexagons or squares, that sit on a regular lattice. Every tile has the same size, so every
region gets a visual weight that does not depend on its land area. Large, thinly populated regions
no longer dominate the picture, and small ones stay visible.

The hard part is the placement. The picture should still look like the map: regions that border
each other in the input should touch, regions that do not border each other should not, an island
should stay apart from the mainland, and a region should sit roughly where it is in the input. These
goals conflict, because a lattice cannot reproduce every outline exactly. The layout therefore
measures how well a placement meets each goal, and searches for the placement with the best total.

The tile layout (`layout="tiles"`, class `TileLayout`) gives every region one tile, or an exact
number with `tile_count`, and keeps the tiles of a `group_by` group together. It uses two methods:

- **One tile per region, no grouping.** The layout makes a first placement with a
  [linear assignment](#step-1-a-first-placement) and then improves it by
  [simulated annealing](#step-2-improving-the-placement).
- **`tile_count` or `group_by`.** The layout first decides which lattice tiles may be used
  (**allocation**), then gives those tiles to the regions or groups (**assignment**), and finally
  repairs groups that ended up in several pieces.

With one tile per region, allocation is optional: it runs when `compactness` or `components` ask
for it (see [One tile per region](#one-tile-per-region)).

Source: [layouts/tiles/\_\_init\_\_.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/__init__.py),
[layouts/tiles/\_allocation.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_allocation.py),
[layouts/tiles/\_assignment.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_assignment.py),
[layouts/tiles/\_single.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_single.py),
[layouts/tiles/\_anneal.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_anneal.py),
[layouts/tiles/\_links.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_links.py)

```python
from carto_flow.symbol_cartogram import create_symbol_cartogram, TileLayout

result = create_symbol_cartogram(states, layout=TileLayout())
result = create_symbol_cartogram(districts, group_by="state", layout="tiles")
```

### Terms used on this page

| Term | Meaning |
|---|---|
| **Lattice** | All tiles of the chosen tiling (hexagons, squares, ...) inside a rectangle around the map. |
| **Tile step** | The distance between the centers of two neighboring tiles. Distances in the layout are measured in tile steps, so that they do not depend on the units of the map. |
| **Neighbors** | Two regions whose shared border in the input is long enough to count (defined [below](#one-tile-per-region)). |
| **Touching** | Two tiles that share an edge. |
| **Land part** | A connected area of the map: a mainland, or an island group. Regions of one land part border each other directly or through other regions. |
| **Group** | The regions that share a value in the `group_by` column, such as the districts of one state. |
| **Energy** | A number that measures how bad a placement is. Lower is better. It is the sum of a cost for every defect, and the search tries to make it small. |

## Lattice

The first step is to decide how large the tiles are. A tile has the area that makes the tiles cover
the input: the total area of the input divided by the number of tiles. A map of 50 regions with a
total area of 1000 square units gets tiles of 20 square units. This does not depend on the symbol
sizes or on `size_normalization`.

The symbol in a tile is drawn with the area that the pipeline computed, compared with the area of
that default tile. This area comes from the `size` column, `size_normalization` and, with
`tile_count`, `tile_size_expansion`; `size_max_value` replaces `size_normalization` when given. With the default `size_normalization="max"` the largest symbol
has the area of a tile and fills it, and the other symbols have smaller areas in proportion. With
`"total"` the symbol areas add up to the total input area, so when the sizes differ the largest
symbols are larger than their tiles. With `tile_count`, `tile_size_expansion="shared"` gives each
symbol of a region with k tiles `1 / k` of the area of the symbol of a region with one tile (its
radius is `1 / sqrt(k)` as large), so the k tiles together have the area of one symbol; `"copied"`
gives all tiles of a region the symbol of the region. These options act in the same way with one tile per
region, `tile_count` and `group_by`.

The lattice covers the bounds of the input, enlarged where needed so that it holds at least twice
the needed tiles, which leaves room for tiles to move outward. `rotation` turns the lattice about the center of
the region it covers, and `offset` shifts it by multiples of its two translation vectors (see
[Tiling System](tiling-system.md)).

`tile_scale` changes the area of the tiles. It is a factor on the default tile area: 1 (the default)
gives tiles that cover the input, 1.5 gives tiles with half as much area again, 0.7 gives tiles
with 70 percent of the area. For example, to draw several maps with tiles of one area per unit of
input, give each the same factor. The symbols change with the tiles: a symbol keeps its size
relative to its tile, so when the tile area is 1.5 times as large, the symbol area is too. The
number of tiles of each region does not change. Smaller tiles than the default leave unused tiles
under the land; larger ones make the layout cover more than the land. A larger `tile_scale` also
gives a rounder, more spread-out layout and a different assignment: distances are counted in tile
steps and the positions in the input do not change, so with larger tiles the regions lie closer
together in tile steps and the layout gathers into a blob. A factor that gives a lattice of more
than 200,000 tiles raises `ValueError`. `TileMetrics.tile_size` reports the resulting tile as a
length, as the tilings take it.

The metrics count the enclosed unused tiles (`n_holes`: no path over unused tiles leads to the
edge of the lattice) and those with more than half of their area over the input (`n_land_holes`).

## One tile per region

This path applies without `tile_count` and `group_by` (or with a tile count of 1 everywhere). By
default every region may take any tile of the lattice. Tiles over other land parts are discouraged
only by their cost, in step 1 and in the penalties of step 2.

`compactness` and `components` add a hard limit. When `compactness` is above 0, or `components` is
not `"separate"`, the layout first runs the [allocation](#allocation) of the tile counts path, with
the number of regions as the number of tiles needed. The allocation gives the **usable tiles**:
a set shaped like the map, with a size set by `compactness`, whose tiles each belong to one land
part. A region may then take only the usable tiles of its own land part, in step 1 and in step 2.
Larger `compactness` values give a layout that follows the outline of the map more closely; it
keeps fewer neighbor pairs in contact and adds contacts that the input does not have.
`components="connected"` and `"spaced"` move small land parts toward the largest one, as for the
tile counts path.

The default `compactness=None` is the default of the input: 0 on this path and 0.75 with
`tile_count` or `group_by`. Compactness 0 with `"separate"` uses the whole lattice and every region
may take every tile, so the layout is the one without these options. The same holds for 0 given
explicitly.

### What the layout finds out about the input

Before placing anything, the layout reads three things from the input geometries:

- **Neighbors.** Two regions are neighbors when their shared border is longer than 0.05 of a
  typical region diameter (see
  [`find_bordering_pairs`][carto_flow.geo_utils.adjacency.find_bordering_pairs]). Very short
  contacts, such as two regions that meet at a corner, do not count. Every pair also gets a
  **weight** from 1 to 4: the longer the shared border compared with the shorter of the two
  outlines, the higher the weight, up to a border that takes a quarter of the shorter outline. A
  [supplied adjacency](#supplied-adjacency) matrix replaces the neighbors.
- **Land parts.** The connected components of the union of the regions.
- **Coast.** The part of the outline of each region that has no other region alongside. It is the
  edge of the sea or of the map, and the layout uses it to keep tiles from filling bays.

### Step 1: a first placement

A linear assignment gives every region one tile, so that no tile is used twice and the total cost is
as low as possible. When the layout has usable tiles (see above), a tile that a region may not use
gets a very high cost, so that the region receives a usable tile. It solves exactly the problem of handing out $n$ tiles to $n$ regions at the
lowest total cost, and it does so quickly (the Hungarian algorithm). The cost of putting a region
on a tile has two parts:

1. **Distance.** The squared distance, in tile steps, from the center of the tile to the centroid of
   the region. A tile one step away costs 1, a tile two steps away costs 4, so one large shift is
   worse than two small ones.
2. **Land.** A term of 1.5 × (1 − 2 × own + 2 × other), where *own* is the share of the tile that
   lies on the region's own land part and *other* the share on other land parts. A tile wholly on
   the region's own land part gets −1.5, a tile over open water +1.5, and a tile wholly on another
   land part +4.5. Compared with open water, own land lowers the cost by 3 and another land part
   raises it by 3, so a region prefers tiles over its own land and avoids tiles over another land
   part.

For example, a tile that lies two steps from a region's centroid and wholly on the region's land
part costs $4 - 1.5 = 2.5$ for that region.

The result puts every region near its position, but it looks only at single regions. It does not
know which regions are neighbors, so borders can be lost.

### Step 2: improving the placement

Simulated annealing starts from step 1 and moves regions to tiles at most three steps from their
tile of step 1, and, when there are usable tiles, only to tiles the region may use. It lowers the **energy**: the sum of the same tile cost as in step 1 and the
penalties below. Each penalty stands for something that makes the picture look less like the input.

| Penalty | Weight | Why |
|---|---|---|
| Neighbors that do not touch | 1 to 4, with the share of the shorter outline that the border takes | A shared border in the input should be a shared edge on the lattice. A longer border matters more. |
| Neighbors that touch in a skewed direction | the same weight times a part that grows from 0 to 1, see below | If region A lies east of B in the input, A should not end up south of B. |
| The same for a border that alone connects two groups of regions | 10 | Losing such a border cuts the map in two, so it counts much more. |
| Contact of regions of one land part that are three or more steps apart in the input | 2 | The tiles should not suggest a border that the input does not have. |
| Contact of regions of different land parts | 4 | An island should not touch a mainland it is not part of. |
| A used tile on the coast side of a region with at least a fifth of its outline on the coast | 4 times that share | Leaves the coast open, so that bays and gulfs stay visible. |
| An unused tile surrounded by used tiles | 10 times the share of the tile that lies on land | A hole in the middle of the land looks like a missing region. |
| Each piece of a land part beyond the first | 20 | A mainland should stay in one piece. |

The weights are in units of one squared tile step of displacement, the same unit as the tile cost.
A weight of 4 therefore says that losing a border is as bad as moving a region two steps away from
its place. The weights were tuned on a set of test maps and are not options.

The direction of two touching tiles is compared with the direction between the centroids of the two
regions. Up to half the angle between neighboring tile directions (30 degrees on hexagons, 45 on
squares) the pair costs nothing; from there the part grows with the cosine of the angle and reaches
1 at 120 degrees, where the pair counts as not touching.

Steps in the input are counted over neighbors and regions closer than half a tile. Small land
parts, all but the one with the most regions, that lie within half a tile of each other may touch
without penalty where their regions are fewer than three steps apart. This lets the islands of an
archipelago touch each other.

#### How the search works

Simulated annealing is a way to find a good arrangement when there are far too many arrangements to
try them all. It is named after annealing in metalwork, where slow cooling lets a metal settle into
a low-energy structure. The loop is:

1. Pick a random region and a target tile near it.
2. If another region sits on the target tile, it swaps places with the first one, or is pushed on to
   the next tile, which pushes the region there on in turn, until a free tile ends the chain.
3. Compute how much the move changes the energy.
4. If the energy falls, keep the move. If it rises, keep it with a probability that shrinks as the
   rise grows and as the **temperature** falls. Otherwise undo it.
5. Lower the temperature a little and repeat.

Accepting some moves that make things worse is the key. At the start the temperature is high and
almost any move passes, so regions can leave a poor starting place and escape arrangements from
which no single improving move leads out. By the end the temperature is low and nearly only
improvements pass, so the search settles. The best arrangement seen is the result.

A move sends a region one or two steps, or next to one of its neighbors. A region found on the new
tile swaps places or is pushed on, straight along the direction of the move or along a turning
path. Each run tries 12,000 moves per region. Four independent runs start from the same first
placement with different random seeds and run side by side on threads, and the result with the
lowest energy is taken, which makes a poor outcome of one run unlikely to matter.

The random numbers are seeded, so equal input gives equal output, for every row order. The result is
not guaranteed to have the lowest possible energy; on inputs with many regions, a small change of
the input can change many tiles.

## Supplied adjacency

By default the neighbors come from the borders of the input geometries. The `adjacency` argument of
`create_symbol_cartogram` and `create_layout` lets you say instead which regions should touch, for
example regions that are linked by flows or roads. It is a matrix with one row and column per region
in the row order of the input (rows with a null `size` value are dropped). The tile layout uses it
with one tile per region, which includes a `tile_count` column that is 1 everywhere. With any other
`tile_count` it ignores the matrix and warns. With `tile_count`, `create_layout` also accepts one
row and column per tile.

```python
result = create_symbol_cartogram(states, layout="tiles", adjacency=matrix)
```

Every nonzero entry off the diagonal makes its two regions a pair, in either direction. The value
of a pair is the larger of its two entries. The pair weighs `1 + 3 * min(value / 0.25, 1)`: from 1
to 4, as a geometric border weighs by its share of the shorter outline. A value of 0.25 or more
gives the full weight of 4, a value of 0.125 gives 2.5. A pair that alone connects two groups of
regions weighs 10. All other pairs of a matrix of zeros and ones weigh 4.
The matrix must have shape `(n, n)` with values between 0 and 1 off the diagonal, which all
modes of `compute_adjacency` give. Scale other
measures, such as counts or flows, to that range. Every nonzero entry counts, however small, so a
matrix that links most regions with each other should be thresholded first.

Without `group_by`, the supplied pairs replace the neighbors in the energy of
[one tile per region](#one-tile-per-region): lost and skewed borders, the pairs of weight 10, the
moves next to a neighbor, and the steps that decide which contacts are false. The matrix does not
change the linear assignment of step 1, the directions between regions, the coasts or the land
parts. As a consequence:

- Regions only move up to three tiles from their tile of step 1, so a pair of regions that are far
  apart in the input may stay apart.
- A pair that is left out of the matrix is not rewarded for touching. It may still touch without
  penalty when the two regions lie within half a tile of each other.
- A pair across separate land parts does not merge them. Each land part is still placed by its own
  position and kept in one piece, the two linked regions may touch without penalty, and other
  contacts between the parts still cost.

With `group_by`, groups are allocated and assigned without the matrix, so every group receives the
same tiles with and without it, and the members are matched to those tiles by their centroids. The
members of each group then exchange tiles: seeded simulated annealing lowers the weight of the
supplied pairs that do not touch or touch in a skewed direction, within and across groups, plus the
squared distance in tile steps of every region from its matched tile. A pair whose regions lie in
groups whose tiles do not touch cannot be brought into contact. Contacts of regions that are not a
pair are not penalized.

## Tile counts and groups

With `tile_count`, a region gets the given number of tiles. With `group_by`, the regions of a group
get tiles that together form one block. Both are harder than one tile per region, because the tiles
of a group have to be connected and a block has to be shaped like the group. The layout works in
three stages: allocation decides which tiles may be used, assignment gives them to the regions or
groups, and repair reconnects groups that were split.

A **unit** below is what receives tiles: the region itself with `tile_count`, or the group with
`group_by`.

### Allocation

Allocation answers the question "which part of the lattice may the units use?" It does not yet say
who gets which tile. Its result, the set of usable tiles, has the shape of the map, so the
assignment can only choose tiles in the right places.

1. **Split the map into land parts.** The input geometries are split into land parts: connected
   components of their union, where components joined by one multi-part region form one part. A
   mainland and a distant island group are two parts. Each part needs as many tiles as the
   regions in it, summed.

2. **Decide how many tiles may be used.** The number of usable tiles follows the `compactness`
   option on a geometric scale,

    `n_allowed = round(n * (m / n) ** (1 - compactness))`,

    with `n` tiles needed and `m` lattice tiles in the window. Compactness 1 uses exactly `n`
    tiles, compactness 0 uses all `m`. For example, with 100 tiles needed and 400 in the window:

    | `compactness` | Usable tiles |
    |---|---|
    | 1 | 100 |
    | 0.75 | 141 |
    | 0.5 | 200 |
    | 0 | 400 |

    At compactness 1 the tiles follow the outline of the map exactly, but a region may have to move
    far from its place. Spare tiles let regions stay near their position, at the cost of a looser
    outline. Each land part receives tiles in proportion to the tiles it needs.
    The default `compactness=None` is 0.75 on this path.

3. **Shape the usable tiles like the map.** Imagine the outline of a land part shrunk to a dot and
   then slowly enlarged about its center. A lattice tile that the growing outline covers early lies
   deep inside the part; one covered late lies near its edge. The tiles are taken in the order of
   the smallest scaled copy of the part's outline that contains their centers, so the allowed set
   follows the silhouette of the part: a smaller `n_allowed` gives a smaller copy of the same shape.

4. **Clean up.** Each part is made one connected piece. Tiles that leave a pocket (an unused tile
   with most neighbors used) are filled by moving tiles of the largest part.

`components` sets how land parts relate:

- `"separate"`: each part sits at its own position.
- `"connected"`: smaller parts are placed against the tiles that the earlier parts need, on the side
  of their real position. All parts then take their spare tiles in turn, so the distance between
  parts does not grow with the number of spare tiles.
- `"spaced"`: as connected, with one unused tile between the parts.

A geometry with a part far from its largest one, such as an overseas territory, has its centroid
between the two and widens the lattice window. The layout warns when that moves the centroid by
more than one tile step.

A region may only use tiles of its own land part, in every mode. Land parts always come from the
input geometries, also with `pre_morph`. With `"separate"`, the smaller land parts choose their
tiles before the largest one, so that the largest part flows around them and a small part is not
pushed away by the tiles of a large neighbor.

A region with parts more than one tile away from its main part receives a share of its tile count
for each remote part, in proportion to area, when the share rounds to at least one tile. With one
tile the tile goes to the main part. For example, a region with 5 tiles and parts of area 6, 3 and
1 gives the parts 3, 2 and 0 tiles: the exact shares are 3, 1.5 and 0.5, and the one tile that the
whole numbers leave over goes to the part with the larger fraction left (the first of equals).

### Assignment

Assignment gives the usable tiles to the units. Every unit has a **capacity** equal to its tile
count: the number of tiles it must receive. The cost of giving a tile to a unit is the squared
distance, in tile steps, from the tile center to the unit's geometry, plus 0.1 times the squared
distance to its centroid. The distance to the geometry is 0 for a tile inside it, so the centroid
term is what tells the tiles inside a large unit apart and pulls its tiles toward its middle.

Finding the cheapest way to give every tile to one unit, with each unit receiving exactly its
capacity, is an **optimal transport** problem. Because every tile goes whole to a single unit it is
a linear assignment, which is solved exactly: a unit with capacity 3 is written as three identical
rows. Tiles that no unit needs, because the allocation provides spare ones, go to a **reserve**. A
tile in the reserve costs the distance of the tile to the boundary of the convex hull of the
allowed tiles. The convex hull is the smallest convex shape that holds the allowed tiles, so the
cheapest tiles to leave unused are the outer ones, and the unused tiles end up at the edge and not
as holes in the middle. The solve is repeated in three passes, each adding one to the reserve cost
of a tile per used neighbor from the previous result, which moves remaining gaps toward the edge.

The result is the cheapest by distance, but nothing makes each unit connected: a unit can end up
with a tile on the far side of another unit. Two repairs run one after the other, and are repeated
while they reduce the number of split units:

1. **Swap search.** It exchanges one tile each between neighboring units when that lowers the
   number of extra pieces of the two units, or keeps it and lowers the cost. Both units keep their
   size.
2. **Chain moves.** A stray tile that a swap cannot fix is moved along a chain of up to four
   units after the split one. For example, unit A has a stray tile S. In the shortest chain, A takes a
   tile T of its neighbor B that lies next to A's main piece, and B takes S, which must lie next to
   B. In the next longer chain, A takes a tile T1 of B, B takes a tile T2 of C to make up for it, and C
   takes S. A chain is applied only if the number of pieces falls and no unit on it gains a piece.
   Every unit keeps its size.

Within a group, tiles go to the group's geometries by matching their centroids. The tiles of a
group form a block that is shifted and scaled against the group on the map, so the centroids of the
members are first fitted to the block by translation and uniform scaling (same center, same
spread), and then each tile goes to the member whose fitted centroid is nearest, with every member
getting exactly its tile count. With `group_by`, a [supplied adjacency](#supplied-adjacency) matrix
then rearranges the members of each group.

Contiguity is not guaranteed at `compactness=1`, where no tile is spare, nor for compactness close
to it, and a lattice offset can leave a group in two pieces at lower values. The layout warns when
groups remain in more than one piece. Below that range the repair normally finds a contiguous
solution.

## Symbol rows

`result.symbols` has one row per used tile, in the order of the input rows. The tiles of a region
with `tile_count` follow each other in the order of the tile index. `original_index` is the input
row of the symbol. `group_index` is the group with `group_by`, and with `tile_count` the region,
which is its own group; it is absent without `group_by` and `tile_count`.
`get_displacement_vectors()` and `plot_displacement` measure from the centroid of the symbol's region.

## Pre-morph

`pre_morph=True` morphs the geometries with the flow cartogram to equal area per tile before the
assignment; the assignment then draws tiles to the morphed geometries. In the morphed map, each
region already has the area that its tiles will cover, so the regions sit nearer to the places
where their tiles will be. This is most useful when region sizes differ widely. The land parts
stay those of the input.

## Cost and limits

- One tile per region: run time grows with the number of regions, about 1 second for 50, 6
  seconds for 400 and 27 seconds for 1800 on a machine with four or more cores. The first run after
  installation also compiles the annealing code, which takes several seconds.
- Tile counts and groups: the assignment is dense in the number of usable tiles, so time and memory
  grow with its square. The layout warns when the dense matrices are estimated to exceed 2 GB,
  which is `8 * (pieces * lattice tiles + 3 * usable tiles ** 2)` bytes.
- The result does not depend on the order of the input rows: regions are processed in the order of
  their centroid x, y and area.
- The layout does not reproduce every shape feature; a region can sit a hop away from some of
  its neighbors, and unused tiles can remain inside the map.

## Choosing a layout

| Need | Layout |
|---|---|
| One tile per region, symbol size encodes a value | `tiles` |
| Exact tile counts per region | `tiles` |
| Groups of tiles kept together | `tiles` |
| Control of how far tiles may spread from the outline | `tiles` (`compactness`) |
| Symbols that keep a circular form and touch their neighbors, without a lattice | `packing` |
