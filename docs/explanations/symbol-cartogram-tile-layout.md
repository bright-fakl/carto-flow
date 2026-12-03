# Tile Layout Algorithm

## Overview

The tile layout (`layout="tiles"`, class `TileLayout`) places every region on tiles of a regular
lattice, one tile per region or an exact number with `tile_count`, and keeps the tiles of a
`group_by` group together. One algorithm serves both cases. It works in two stages that can be
inspected separately: **allocation** decides which lattice tiles may be used, **assignment** gives
those tiles to the regions.

Source: [layouts/tiles/\_\_init\_\_.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/__init__.py),
[layouts/tiles/\_allocation.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_allocation.py),
[layouts/tiles/\_assignment.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_assignment.py),
[layouts/tiles/\_descent.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_descent.py),
[layouts/tiles/\_constraints.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/tiles/_constraints.py)

```python
from carto_flow.symbol_cartogram import create_symbol_cartogram, TileLayout

result = create_symbol_cartogram(states, layout=TileLayout(compactness=0.75))
result = create_symbol_cartogram(districts, group_by="state", layout="tiles")
```

## Lattice

A tile has the mean area of a needed tile: total input area divided by the number of tiles. The
lattice covers the bounds of the input, enlarged where needed to hold at least twice the needed
tiles. `rotation` and `offset` turn and shift it as for the grid and mosaic layouts.

## Allocation

The input geometries are split into **land parts**: connected components of their union, where
components joined by one multi-part region form one part.

The number of usable tiles follows the `compactness` option on a geometric scale,

`n_allowed = round(n * (m / n) ** (1 - compactness))`,

with `n` tiles needed and `m` lattice tiles in the window. Compactness 1 uses exactly `n` tiles,
compactness 0 uses `m` tiles. Each land part receives tiles in proportion to the tiles it needs. The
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

## Assignment

### One tile per region

Tiles are assigned by the transport problem below with a capacity of 1 per region, solved exactly. The
cost of a tile is the squared distance, in tile steps, from its center to the region geometry, plus
0.1 times the squared distance to its centroid. The surplus tiles go to a reserve whose cost is
the distance of a tile to the boundary of the convex hull of the allowed tiles, so unused tiles
end up on the edge of the allowed set and not as holes inside it.

A contact descent then swaps regions that are within three hops and moves regions to free tiles
within two hops, while the energy drops. The energy is 0.5 times the displacement plus 0.5 times
the squared hop gap of neighboring regions that do not touch (capped), plus 0.5 for each pair of
touching regions that are not neighbors, plus one per pocket. Neighbors are regions whose
shared border is longer than 0.05 tile; see
[`find_bordering_pairs`][carto_flow.geo_utils.adjacency.find_bordering_pairs]. With
`protect_contacts=True` a move that lowers the number of touching neighbor pairs among the moved
regions is rejected, and the result is kept only if at least as many neighbor pairs touch as in
the unprotected descent.

### Tile counts and groups

With `tile_count` or `group_by`, the group (the region itself with `tile_count`) has a capacity
equal to its tile count, and the same transport problem is solved exactly with replicated rows.
The reserve cost gains one per used neighbor of an unused tile, from the previous solution, in
three passes. The result is repaired by two steps, repeated while they reduce the number of split
groups:

1. A swap search exchanges tiles between neighboring groups when that lowers the number of extra
   components of the two groups, or keeps it and lowers the cost.
2. Chain moves shift a stray tile along up to three groups.

Within a group, tiles go to the group's geometries by matching their centroids, after fitting the
centroids to the tiles by translation and uniform scaling.

Contiguity is not guaranteed at `compactness=1`, where no tile is spare, nor for compactness close
to it, and a lattice offset can leave a group in two pieces at lower values. The layout warns when
groups remain in more than one piece. Below that range the repair normally finds a contiguous
solution.

## Constraints

Both options are off by default.

### Holes

A **hole** is a connected set of unused tiles, enclosed by used tiles, that does not reach the edge
of the lattice window. The result metrics report `n_holes` and `n_hole_tiles`.

`max_hole_tiles=N` limits the size of a hole to `N` tiles; with `0` no hole is left. After the
assignment, the tiles of each larger hole become usable, including tiles outside the allocation,
and receive a cost on being left unused. The assignment is then solved again, repeatedly while
larger holes remain, and the solution with the fewest tiles in such holes is kept. The tile counts
do not change, so the tiles that a hole gains are given up elsewhere, normally on the outline. The
contact descent rejects a move that creates a larger hole. Filling holes can raise displacements,
and the layout warns when larger holes remain.

### Anchors

`anchors` sets the position of selected regions, keyed by the index label of the input:

```python
TileLayout(anchors={
    "Alaska": (-2.4e6, -1.3e6),  # a point in data coordinates
    "Hawaii": {"relative_to": "Alaska", "offset": (4, 0)},  # tile steps from another region
})
```

An offset is counted in tile steps, the distance between neighboring tile centers, along the data
axes. It starts at the anchored position of the other region, or at the centroid of its geometry if
that region is not anchored.

A region of one tile is fixed to the lattice tile nearest to the anchor, and no other region can
use that tile. A region or group of more tiles has its geometry moved so that its centroid lies at
the anchor; the assignment then draws its tiles to the moved geometry, so the tiles are close to
the anchor but not fixed. Land parts and allocation follow the moved geometry.

The lattice window grows to hold anchors outside it, up to the longer side of the window beyond
each edge. It grows equally on opposite sides, so the tiles of the original window keep their
positions. `compactness` keeps referring to the window of the input geometries.

## Pre-morph

`pre_morph=True` morphs the geometries with the flow cartogram to equal area per tile before the
assignment; the assignment then draws tiles to the morphed geometries. It is most useful when
region sizes differ widely. The land parts stay those of the input.

## Cost and limits

- The assignment is dense in the number of usable tiles: time and memory grow with its square. The
  layout warns when the dense matrices are estimated to exceed 2 GB, which is
  `8 * (pieces * lattice tiles + 3 * usable tiles ** 2)` bytes.
- The result is deterministic and does not depend on the order of the input rows: regions are
  processed in the order of their centroid x, y and area.
- The layout does not reproduce every shape feature; a region can sit a hop away from some of
  its neighbors, and at low compactness a few pockets can remain.

## Choosing a layout

| Need | Layout |
|---|---|
| One tile per region, symbol size encodes a value | `grid` or `tiles` |
| Exact tile counts per region | `mosaic` or `tiles` |
| Groups of tiles kept together | `mosaic` or `tiles` |
| Control of how far tiles may spread from the outline | `tiles` (`compactness`) |
| A limit on holes, or fixed positions for selected regions | `tiles` (`max_hole_tiles`, `anchors`) |
