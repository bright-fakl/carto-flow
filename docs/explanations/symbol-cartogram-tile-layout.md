# Tile Layout Algorithm

## Overview

The tile layout (`layout="tiles"`, class `TileLayout`) places every region on tiles of a regular
lattice, one tile per region or an exact number with `tile_count`, and keeps the tiles of a
`group_by` group together. Both cases share the lattice. With one tile per region and no grouping,
simulated annealing places the regions. With `tile_count` or `group_by`, **allocation** decides
which lattice tiles may be used and **assignment** gives those tiles to the regions. Allocation
with `compactness` and `components` is optional with one tile per region.

Source: [layouts/tiles/\_\_init\_\_.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/__init__.py),
[layouts/tiles/\_allocation.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_allocation.py),
[layouts/tiles/\_assignment.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_assignment.py),
[layouts/tiles/\_single.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_single.py),
[layouts/tiles/\_links.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_links.py)

```python
from carto_flow.symbol_cartogram import create_symbol_cartogram, TileLayout

result = create_symbol_cartogram(states, layout=TileLayout())
result = create_symbol_cartogram(districts, group_by="state", layout="tiles")
```

## Lattice

A tile has the area of the largest symbol. The symbol sizes are those of the tiles, so they include
the `size` column, `size_normalization` and, with `tile_count`, `tile_size_expansion`. With the
default `size_normalization="max"` the largest symbol has the mean area of a needed tile, the total
input area divided by the number of tiles, and tiles of equal size give that area whatever the
normalization. With `"total"` the symbol areas sum to the total input area, so tiles are larger
than the mean when the sizes differ, and the layout covers more than the land. Each symbol is drawn
in its tile at its size relative to the largest symbol. With `tile_count`,
`tile_size_expansion="shared"` makes each symbol of a region with k tiles `1 / sqrt(k)` times as
large as the symbol of a region with one tile; `"copied"` gives all tiles of a region the size of
the region. These options act in the same way with one tile per region, `tile_count` and
`group_by`. The lattice covers the bounds of the input, enlarged where needed to hold at least twice the needed
tiles. `rotation` and `offset` turn and shift it as for the grid and mosaic layouts.

`tile_size` sets the size of the tiles instead of `size_normalization`, in the units that `TileMetrics.tile_size` reports,
for example to draw several maps with tiles of one size. The number of tiles of each region does
not change. Smaller tiles than the default leave unused tiles under the land; larger ones make the
layout cover more than the land. A size that gives a lattice of more than 200,000 tiles raises
`ValueError`.

The metrics count the enclosed unused tiles (`n_holes`: no path over unused tiles leads to the
edge of the lattice) and those with more than half of their area over the input (`n_land_holes`).

## One tile per region

This path applies without `tile_count` and `group_by` (or with a tile count of 1 everywhere). By
default it uses the whole lattice, and a region may take a tile of any land part (a tile over
another land part costs more, see step 1).

`compactness` and `components` restrict this, with the
[allocation](#allocation) of the tile counts path: when `compactness` is above 0, or `components`
is not `"separate"`, the allocation first chooses the usable tiles, with `n` the number of regions,
and each region may then take only the usable tiles of its own land part, in step 1 and in step 2.
The default `compactness=None` means 0 on this path, which with `"separate"` restricts nothing, so
the layout is the same as without the options; 0 given explicitly is the same. Larger values give a
more compact layout that follows the outline of the map; it keeps fewer neighbor pairs in contact
and adds contacts that the input does not have. `components="connected"` and `"spaced"` move small land parts toward the largest one,
as for the tile counts path. With `tile_count` or `group_by` the default is 0.75.

The inputs are the neighbors of each region, those whose shared border is longer than 0.05 of a
typical region diameter (see
[`find_bordering_pairs`][carto_flow.geo_utils.adjacency.find_bordering_pairs]), the **land
parts** (connected components of the union of the regions), and the **coast** of each region, the
part of its outline without another region alongside. A [supplied adjacency](#supplied-adjacency)
matrix replaces the neighbors.

1. A linear assignment gives every region one tile. The cost of a tile is the squared distance, in
   tile steps, from its center to the centroid of the region, minus a reward of up to 1.5 for the
   share of the tile that lies on the region's land part, plus a cost of 3 times the share that
   lies on other land parts.
2. Simulated annealing starts from step 1 and moves regions to tiles at most three steps from
   their tile of step 1. It lowers the sum of the same tile cost and these penalties:

    | Penalty | Weight |
    |---|---|
    | Neighbors that do not touch | 1 to 4, with the share of the shorter outline that the border takes |
    | Neighbors that touch in a skewed direction | the same weight times a part that grows from 0 to 1, see below |
    | The same for a border that alone connects two groups of regions | 10 |
    | Contact of regions of one land part that are three or more steps apart in the input | 2 |
    | Contact of regions of different land parts | 4 |
    | A used tile on the coast side of a region with at least a fifth of its outline on the coast | 4 times that share |
    | An unused tile surrounded by used tiles | 10 times the share of the tile that lies on land |
    | Each piece of a land part beyond the first | 20 |

    The direction of two touching tiles is compared with the direction between the centroids of
    the two regions. Up to half the angle between neighboring tile directions (30 degrees on
    hexagons, 45 on squares) the pair costs nothing; from there the part grows with the cosine of
    the angle and reaches 1 at 120 degrees, where the pair counts as not touching.

    Steps in the input are counted over neighbors and regions closer than half a tile. Small land
    parts, all but the one with the most regions, that lie within half a tile of each other may
    touch without penalty where their regions are fewer than three steps apart.

A move sends a region one or two steps, or next to one of its neighbors. A region found on the new
tile swaps places or is pushed on, straight along the direction of the move or along a turning
path. Four independent runs of 12,000 tried moves per region run side by side on threads, and the
result with the lowest sum is taken. The random numbers are seeded, so equal input gives equal
output, for every row order. The result is not guaranteed to have the lowest possible sum; on
inputs with many regions, a small change of the input can change many tiles.

## Supplied adjacency

The `adjacency` argument of `create_symbol_cartogram` and `create_layout` describes which regions
are neighbors, as a matrix with one row and column per region in the row order of the input (rows
with a null `size` value are dropped). The tile layout uses it with one tile per region, which
includes a `tile_count` column that is 1 everywhere. With any other `tile_count` it ignores the
matrix and warns. With `tile_count`, `create_layout` also accepts one row and column per tile.

```python
result = create_symbol_cartogram(states, layout="tiles", adjacency=matrix)
```

Every nonzero entry off the diagonal makes its two regions a pair, in either direction. The value
of a pair is the larger of its two entries. The pair weighs `1 + 3 * min(value / 0.25, 1)`: from 1
to 4, as a geometric border weighs by its share of the shorter outline. A pair that alone connects
two groups of regions weighs 10. All other pairs of a matrix of zeros and ones weigh 4.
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

### Allocation

The input geometries are split into **land parts**: connected components of their union, where
components joined by one multi-part region form one part.

The number of usable tiles follows the `compactness` option on a geometric scale,

`n_allowed = round(n * (m / n) ** (1 - compactness))`,

with `n` tiles needed and `m` lattice tiles in the window. Compactness 1 uses exactly `n` tiles,
compactness 0 uses all `m`. The default `compactness=None` is 0.75 on this path. Each land part receives tiles in proportion to the tiles it needs. The
tiles are taken in the order of the smallest scaled copy of the part's outline that contains
their centers, so the allowed set follows the silhouette. Each part is then made one connected
piece, and tiles that leave a pocket (an unused tile with most neighbors used) are filled by moving
tiles of the largest part.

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
tiles before the largest one.

A region with parts more than one tile away from its main part receives a share of its tile count
for each remote part, in proportion to area, when the share rounds to at least one tile. With one
tile the tile goes to the main part.

### Assignment

The group (the region itself with `tile_count`) has a capacity equal to its tile count. Tiles are
assigned by exact optimal transport: the capacities are replicated rows of a linear assignment.
The cost of a tile is the squared distance, in tile steps, from its center to the group geometry,
plus 0.1 times the squared distance to its centroid. Surplus tiles go to a reserve whose cost is
the distance of a tile to the boundary of the convex hull of the allowed tiles, plus one per used
neighbor of an unused tile from the previous solution, in three passes. The result is repaired by
two steps, repeated while they reduce the number of split groups:

1. A swap search exchanges tiles between neighboring groups when that lowers the number of extra
   components of the two groups, or keeps it and lowers the cost.
2. Chain moves shift a stray tile along up to three groups.

Within a group, tiles go to the group's geometries by matching their centroids, after fitting the
centroids to the tiles by translation and uniform scaling. With `group_by`, a
[supplied adjacency](#supplied-adjacency) matrix then rearranges the members of each group.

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
assignment; the assignment then draws tiles to the morphed geometries. It is most useful when
region sizes differ widely. The land parts stay those of the input.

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
| One tile per region, symbol size encodes a value | `grid` or `tiles` |
| Exact tile counts per region | `mosaic` or `tiles` |
| Groups of tiles kept together | `mosaic` or `tiles` |
| Control of how far tiles may spread from the outline, with tile counts or groups | `tiles` (`compactness`) |
