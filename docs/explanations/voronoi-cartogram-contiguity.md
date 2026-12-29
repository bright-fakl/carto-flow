# Topology Repair in the Voronoi Cartogram

## Overview

The Lloyd relaxation gives every region a cell of the wanted size, but it does not know which regions belong together.
The districts of a state can end up in several separate pieces, and regions that touch in the input can end up apart.
`group_by` names the column that says which regions belong together. What it does depends on the cell areas:

| Cells | What keeps a group together | Guarantee |
|---|---|---|
| Equal areas (no `weights`) | After the points have settled, cells are exchanged between regions | Each group is in one piece, or a `UserWarning` names those that are not |
| Areas by `weights` | A spring pulls the regions of a group together during the run | None: most groups end up in one piece, some keep stray cells |

Exchanging cells ignores their sizes, so it is not available with `weights`.

## The repair

The repair changes which region owns which cell. No cell changes its shape, so the areas stay as they are. It has
three stages, in this order.

### 1. Groups

Two cells are neighbors when their borders run alongside each other. A group needs repair when its cells are split
further than its input geometries: when its cells form more pieces than the input, or when a piece beside the largest
holds more cells than the input has regions in the corresponding piece. A group on a mainland and an island in the
input may stay in two such pieces. The repair then joins every group as far as it can.

1. **Swaps.** Two neighboring groups exchange one cell each when that lowers the number of extra pieces, or leaves it
   unchanged and brings the cells closer to where the groups lie on the map.
2. **Chains.** A stray cell that no swap can fix changes group along a chain of up to three other groups. Each group of
   the chain takes one cell from the next, and the group of the stray cell gains a cell next to its largest piece.

Every group keeps its number of cells. The regions of a group whose cells changed are then matched to its cells: the
input centroids of the regions are moved and scaled onto the cells of the group, and each region takes the nearest.
The [symbol tile layout](symbol-cartogram-tile-layout.md) repairs its groups with the same swaps and chains.

### 2. Neighbors

Pairs of regions that touch in the input but not in the cartogram are brought together by swapping the cells of two
regions, when that raises the number of touching input pairs.

### 3. Directions

Among touching cells, the direction from one to the other is compared with the direction between the input centroids.
Two regions swap cells when that turns directions toward those of the input without separating touching pairs.

Stages 2 and 3 make a swap only if no group ends up in more pieces.

## Using it

### With `group_by`

With `group_by` and no `weights`, the run ends with stages 1 and 3:

```python
from carto_flow.voronoi_cartogram import create_voronoi_cartogram

result = create_voronoi_cartogram(districts, group_by="state")
```

`VoronoiOptions.fix_topology` turns the repair off (`False`), or on for a run without `group_by` (`True`), where it
runs stages 2 and 3. A [`TopologyRepair`](../reference/voronoi_cartogram/options.md) chooses the stages:

```python
from carto_flow.voronoi_cartogram import TopologyRepair, VoronoiOptions

# also bring input neighbors together
result = create_voronoi_cartogram(
    districts,
    group_by="state",
    options=VoronoiOptions(fix_topology=TopologyRepair(adjacency=True)),
)
```

Stage 2 trades directions for neighbors.

With `weights`, `group_by` sets `VoronoiOptions.intra_group_spring` to `0.5`; `intra_group_spring=0` switches it off. A
run with the spring can stop as `"stalled"`, with exact areas, when the pull keeps the points moving.

### On a result

`repair_topology()` runs the same stages on an unweighted result and reports the state before and after:

```python
report = result.repair_topology("state")
print(report.after)
```

`make_groups_contiguous()` runs stage 1 on a GeoDataFrame of cells. It has no input geometries, so it makes every group
one piece.

## Limits

- A group cannot be joined across a gap in the outline, such as between a mainland and an island, and the chains are too
  short to move a large stray piece a long way. The remaining splits are named in a `UserWarning`.
- Each part of an outline that is not connected to the rest holds as many cells as its area gives it. On a world map
  with equal areas the Americas get more cells than they have countries, so cells of another continent lie there and
  cannot be joined to it. `premorph` sizes each part by the regions on it, which avoids this.
- Groups that are scattered over the input map can only be joined by moving regions far from their neighbors.

## Topology Analysis

`analyze_topology()` reports three kinds of issues:

| Issue | Attribute | Description |
|---|---|---|
| Discontiguous groups | `discontiguous_groups` | The pieces of a group beyond its largest one |
| Violated adjacency | `violated_adjacency` | Input neighbors whose cells do not touch |
| Misaligned orientation | `misaligned_orientation` | Touching pairs whose direction is reversed against the input |

## Source Reference

- [`geo_utils/contiguity.py`](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/geo_utils/contiguity.py): the group repair and the neighbor stage
- [`voronoi_cartogram/contiguity.py`](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/voronoi_cartogram/contiguity.py): the direction stage and `make_groups_contiguous()`
