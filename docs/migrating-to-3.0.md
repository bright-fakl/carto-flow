# Migrating to 3.0

carto-flow 3.0 replaces the grid and mosaic symbol layouts with one tile layout (`layout="tiles"`), removes the names that
were deprecated in 2.x, and generates all tilings with [isotile](https://github.com/bright-fakl/isotile). The flow,
proportional, Voronoi and non-contiguous cartogram APIs keep their calls; the removed deprecated names in them are listed
[below](#removed-deprecated-names). The exception is the Voronoi cartogram, whose
[backends are replaced by plain settings](#voronoi-one-method-with-plain-settings) and whose
[land distance](#voronoi-land-distance) is removed.

Each section gives the 2.x call, the 3.0 call, and what happens if the 2.x call is left in place: an exception, a warning,
or silently different output. Code blocks that start with `# 2.x` show code for carto-flow 2.x and do not run in 3.0; the
other blocks run in 3.0 and share the variable `states`. The full list of changes is in the [changelog](changelog.md).

```python
import carto_flow.data as examples
import carto_flow.symbol_cartogram as smb

states = examples.load_us_census(population=True)
```

## What changes for the results

Every grid and mosaic result differs from the result of 2.x, and so does the result of any other layout that places
symbols on a tiling. The tile layout is another algorithm, and the tilings place their lattice at the center of the region
instead of at a corner or at the origin, so no tile index of 2.x is valid in 3.0. There is no option that reproduces a 2.x
layout. Arrays of tile indices, assignments and positions saved from 2.x code do not carry over.

The `packing`, `centroid` and `flow_density` layouts are not affected by the tile layout. They are affected by the neighbor
test (see [Neighbors](#neighbors)).

Points taken from a shape depend on the shape only, not on where its vertices are. Most Voronoi results on the sphere
differ from those of 2.x, as does a planar Voronoi cartogram of data with a region whose centroid lies outside it, such
as a world map. Colors by position and the center of a globe view or of `equal_area_crs(data=...)` change slightly.

## From the grid layout to the tile layout

The key `"grid"`, the class `GridBasedLayout` and the options class `GridBasedLayoutOptions` are replaced by `"tiles"`,
`TileLayout` and `TileLayoutOptions`.

```python
# 2.x
carto = smb.create_symbol_cartogram(
    states,
    "Population",
    layout=smb.GridBasedLayout(tiling="hexagon", spacing=0.05),
)
```

```python
# 3.0
carto = smb.create_symbol_cartogram(
    states,
    "Population",
    layout=smb.TileLayout(tiling="hexagon", spacing=0.05),
    show_progress=False,
)
carto.plot(facecolor="Population (Millions)")
```

`create_symbol_cartogram(states, "Population", layout="tiles")` gives the same result with the default options.

**If you change nothing:** `layout="grid"` raises `ValueError` ("The 'grid' layout was removed in carto-flow 3.0.0; use
'tiles'."). Importing `GridBasedLayout`, `GridBasedLayoutOptions` or `GridMetrics` raises `ImportError`
with the same message. Importing `carto_flow.symbol_cartogram.layouts.grid` raises `ModuleNotFoundError`.

### Tile size and symbol size

`tile_size`, a length, is replaced by `tile_scale`, a factor on the tile area. The tile layout gives every tile the area
that makes the tiles cover the input: the total area of the geometries divided by the number of tiles. The option scales
that area:

```python
carto = smb.create_symbol_cartogram(
    states,
    "Population",
    layout=smb.TileLayout(tile_scale=1.5),
    show_progress=False,
)
```

At `tile_scale=1.5` a tile has 1.5 times the area (1.22 times the edge length of a square tile), the layout extends beyond
the land, and symbols grow with their tiles. At `tile_scale=0.7` a tile has 70 percent of the area and unused tiles remain
under the land. A larger scale gives a rounder, more spread-out layout and a different assignment, because distances are
counted in tile steps while the input positions stay fixed. There is no conversion from a 2.x `tile_size`: the grid layout
derived the tile from the largest symbol, and the tile layout derives it from the total area, so start from the default 1.
`TileMetrics.tile_size` remains a length.

Symbols keep their size relative to the tile. With `size_reference="max"` (the default of the tile layout, see
[Symbol sizes](#symbol-sizes)) the largest symbol fills its tile. With `"mean"` the areas of the symbols add up to the
total area of the geometries, so the largest symbols can be larger than their tile. The tile does not depend on
`size_reference`.

With `tile_size_expansion="shared"` and `tile_count`, a region with k tiles draws each of its symbols with 1/k of the area
of the symbol of a region with one tile.

### Options of the grid layout

| 2.x | 3.0 |
|---|---|
| `tiling`, `spacing`, `rotation`, `offset`, `morph_options` | same names |
| `tile_size` | `tile_scale`, a factor on the tile area (default 1) |
| `morph` | `pre_morph` (default False) |
| `origin_weight`, `neighbor_weight`, `topology_weight` | removed; the tile layout keeps neighbors in contact and close to their direction without weights |
| `compactness` (a weight of the grid layout) | removed; `TileLayout.compactness` has another meaning (see below) |
| `fill_holes`, `min_hole_fraction`, `fix_islands`, `verbose`, `grid_size` | removed |
| `symbol_shape`, `symbol_orientation` | removed; symbols follow the tile |

Passing a removed option to `TileLayout` raises `TypeError` for an unknown argument.

## From the mosaic layout to the tile layout

```python
# 2.x
carto = smb.create_symbol_cartogram(
    states,
    "Population",
    layout=smb.MosaicLayout(tiling="hexagon", morph=True, extra_tile_rings=1),
)
```

```python
# 3.0
carto = smb.create_symbol_cartogram(
    states,
    "Population",
    layout=smb.TileLayout(tiling="hexagon", pre_morph=True),
    show_progress=False,
)
```

**`pre_morph` defaults to False.** `MosaicLayout(morph=True)` was the default, so a 2.x call that did not pass `morph`
morphed the input, and `TileLayout()` does not. Pass `pre_morph=True` to keep the pre-morph. It is recommended when region
sizes differ widely; with `pre_morph=False` the tile layout assigns by the input geometries. `morph_options` keeps its name;
`None` there gives `MorphOptions()`.

**If you change nothing:** `layout="mosaic"` raises `ValueError` ("The 'mosaic' layout was removed in carto-flow 3.0.0; use
'tiles'."), and the removed classes raise `ImportError`, as for the grid layout. `HungarianOptions` and `MosaicMetrics` are
removed.

### Options of the mosaic layout

| 2.x | 3.0 |
|---|---|
| `tiling`, `spacing`, `rotation`, `offset`, `morph_options` | same names |
| `morph` | `pre_morph` (default False; the mosaic default was True) |
| `tile_size` | `tile_scale`, a factor on the tile area (default 1) |
| `extra_tile_rings`, `min_overlap_frac` | removed; `compactness` sets how many spare tiles the layout may use |
| `min_one_tile_per_region` | removed; a region gets the number of tiles in `tile_count`, and a count of 0 gives it no tile |
| `hungarian_options` | removed |

`extra_tile_rings` and `min_overlap_frac` chose which lattice tiles were available to a region. In the tile layout
`compactness` does this on a geometric scale: with `n` tiles needed and `m` lattice tiles, the layout may use
`round(n * (m / n) ** (1 - compactness))` tiles. At 1 it uses exactly `n` tiles and follows the outline of the map, at the cost
of larger displacements, and groups may be left in more than one piece. Below 1, surplus tiles let regions stay near their
position, and the layout repairs groups that are split. `components` sets how separate land masses are placed: `"separate"`
at their own position (default), `"connected"` against the block of the largest land mass, or `"spaced"` with one unused tile
between them and the block. A region only uses tiles of its own land mass.

`compactness=None` is the default. It resolves to 0.75 with `tile_count` or `group_by`, and to 0 with one tile per region. With
one tile per region, `compactness=0` and `components="separate"` restrict nothing.

### Tile counts and groups

`tile_count` and `group_by` work as in the mosaic layout; the grid layout raised `ValueError` for `group_by`. Regions with a tile count get
one symbol for each tile, and a group's tiles form one block:

```python
states["Seats"] = (states["Population"] / states["Population"].sum() * 435).round().clip(lower=1).astype(int)

layout = smb.create_layout(
    states,
    tile_count="Seats",
    layout=smb.TileLayout(compactness=0.75),
    show_progress=False,
)
tilegram = layout.style()
tilegram.plot(source_gdf=states, facecolor="Region")

carto = smb.create_symbol_cartogram(
    states,
    tile_count="Seats",
    tile_size_expansion="shared",
    layout="tiles",
    show_progress=False,
)

grouped = smb.create_layout(states, group_by="Region", layout="tiles", show_progress=False)
```

A column of tile counts that contains NaN raises `ValueError`.

### `tile_map_cartogram`

`tile_map_cartogram(gdf)` keeps its name and signature. It places one hexagon per region with `TileLayout`, so it returns
other tiles than in 2.x.

## Results, plotting and saved files

### The result class

`GridLayoutResult` and `MosaicLayoutResult` are replaced by `TileLayoutResult`, which has the fields `tiles_gdf`,
`regions_gdf`, `counts` and `allowed_tile_indices`. `allowed_tile_indices` replaces `core_tile_indices` and
`pool_tile_indices`: the lattice tiles the layout was allowed to use. The metrics are `TileMetrics`
(`result.layout_result.metrics.algorithm`), which replaces `GridMetrics` and `MosaicMetrics`.

```python
carto = smb.create_symbol_cartogram(states, "Population", layout="tiles", show_progress=False)
lr = carto.layout_result
print(type(lr).__name__, lr.layout_type)
print(lr.metrics.algorithm.n_tiles, lr.metrics.algorithm.n_allowed, lr.metrics.algorithm.tile_size)
```

### Symbol order

The symbols of a tile result are listed by region in input row order, then by tile. For one tile per region, row `i` of
`carto.symbols` is input row `i`, as for the grid layout. With `tile_count` the column `original_index` gives the region of
each symbol, and `group_index` is the region of the symbol. Code that relied on the symbols following the tile index of the
mosaic layout must use these columns.

### Plotting the tiling

`plot_tiling` of a tile result marks the allowed tiles with `show_allowed=True` and one edge color `allowed_edgecolor`. It
replaces `show_pool`, `core_edgecolor`, `ring_edgecolor` and `pool_linewidth`:

```python
carto.plot_tiling(show_allowed=True, allowed_edgecolor="gray")
```

The other arguments (`show_symbols`, `show_assigned`, `show_unassigned`, `assigned_color`, `unassigned_color`,
`tile_edgecolor`, `tile_linewidth`, `tile_alpha`) are unchanged. The removed arguments raise `TypeError`.

### `SymbolShape` and `SymbolOrientation`

Both enums are removed, with `GridBasedLayoutOptions.symbol_shape` and `symbol_orientation`; nothing read them. Symbols
follow the orientation of their tile. Importing them from `carto_flow` or `carto_flow.symbol_cartogram` raises `ImportError`.
Use `Styling(symbol="hexagon")` (or `"circle"`, `"square"`) to choose the drawn shape.

### Saved results

`SymbolCartogram.load` and `LayoutResult.from_serialized` load files saved by 2.x with `layout_type` `"grid"` or `"mosaic"`
as a `TileLayoutResult` that keeps that `layout_type`. `plot`, `restyle` and `plot_tiling` work. The file does not store the
metrics and `tiles_gdf`, and nothing is recomputed, so both are `None`:

```python
loaded = smb.SymbolCartogram.load("cartogram_2x.json")  # a file saved by 2.x with the grid layout
loaded.plot()
print(type(loaded.layout_result).__name__, loaded.layout_result.layout_type, loaded.layout_result.metrics)
```

The file format of `save` and `load` has not changed, and files written by 2.x load. To get a tile layout for the same
data, compute it again with `layout="tiles"`.

### The index of a symbol cartogram

`SymbolCartogram.to_geodataframe` keeps the index of the input, as the other cartograms do. In 2.x it numbered the rows
from 0. A region with several tiles has its label on every tile; with `level="group"`, a group has the label of its first
row.

| 2.x | 3.0 |
|---|---|
| `cartogram.to_geodataframe()` | `cartogram.to_geodataframe().reset_index(drop=True)` for the numbering of 2.x |

## Voronoi groups and topology repair

`group_by` of `create_voronoi_cartogram` acts by itself. With equal areas, cells are exchanged between regions to join
each group; with `weights`, `VoronoiOptions.intra_group_spring` is `0.5`. Neither guarantees that no group is split. In
2.x, `group_by` alone had no effect on the cells; `fix_topology=False` and `intra_group_spring=0` give that behavior.

| 2.x | 3.0 |
|---|---|
| `fix_topology=10` | `fix_topology=True`; the repair runs once, after the run |
| `TopologyRepair(every=10, ...)` | `TopologyRepair(...)`, without `every` |
| `fix_topology` or `repair_topology()` with `weights` | raises; use `group_by` or `intra_group_spring` |
| `make_groups_contiguous(..., max_passes=, show_progress=, debug=)` | removed arguments |
| `geo_utils.repair_group_assignment` | `geo_utils.repair_contiguity` |

## Splitting

Every cut of `split` gives the requested area, so there is no tolerance to set. With two equal halves the left or lower
one comes first.

| 2.x | 3.0 |
|---|---|
| `split(geom, fractions, tol=0.001)` | `split(geom, fractions)` |

Arguments after `strategy` that were passed by position, such as `treemap_reference`, move up by one; pass them by name.

## Neighbors

The symbol pipeline and the tile layout use one neighbor test. `compute_adjacency` (the arguments `adjacency_mode` and
`distance_tolerance` of `create_symbol_cartogram` and `create_layout`) finds neighbors by the border they share: boundaries
must run alongside each other for more than 5 percent of the mean region diameter. Two changes follow.

- Regions that only touch at a corner are no longer neighbors (US states: Utah and New Mexico, Arizona and Colorado).
- `distance_tolerance` is the width of the buffer around each boundary (default 1 percent of the mean region diameter, the
  diameter of the circle with the mean region area). It was also the minimum shared length.

The adjacency affects `pre_scale` and the `packing` layout. With `pre_scale=True` the connected groups of regions are scaled
to their share of the data, and a group that was held together only by corner contacts is now several groups.
The `packing` layout applies neighbor forces between neighbors, so regions that only touch at a corner no longer attract each other.
Pass `adjacency=` (a boolean matrix) to use your own neighbors. The tile layout does not read `adjacency_mode` and
`distance_tolerance` for its placement; they only build the matrix stored on the result and used by `pre_scale`. The tile layout
uses a supplied `adjacency` only with one tile per region and warns when it ignores it.

```python
carto = smb.create_symbol_cartogram(states, "Population", layout="packing", pre_scale=True, show_progress=False)
```

## Helper functions in `geo_utils`

`find_adjacent_pairs` is removed. `find_bordering_pairs(geometries, buffer, min_length)` takes both distances in coordinate
units and returns `(i, j, shared_length)` tuples:

```python
# 2.x
pairs = find_adjacent_pairs(geometries, distance_tolerance=t, min_shared_length=m)
```

```python
from carto_flow.geo_utils import contact_tolerance, find_bordering_pairs, mean_region_diameter

geometries = list(states.geometry)
t = contact_tolerance(geometries)  # 0.1 percent of the mean of sqrt(area)
m = 0.05 * mean_region_diameter(geometries)
pairs = find_bordering_pairs(geometries, buffer=t, min_length=max(t, m))
print(len(pairs), pairs[0])
```

`find_adjacent_pairs(g, distance_tolerance=t, min_shared_length=m)` is `find_bordering_pairs(g, buffer=t, min_length=max(t, m))`.
Its default `t` is `contact_tolerance(g)`. The shared lengths are now the mean of both directions, and a pair whose border is as
long as the minimum can fall on the other side of the threshold. `mean_region_diameter` and `contact_tolerance` are new.

## Packing names

`CirclePackingLayout`, `CirclePackingLayoutOptions` and `CirclePackingAdvancedOptions` are replaced by `PackingLayout`,
`PackingLayoutOptions` and `PackingAdvancedOptions`, and the layout key `"topology"` by `"packing"`.

| 2.x | 3.0 |
|---|---|
| `CirclePackingLayout` | `PackingLayout` |
| `CirclePackingLayoutOptions` | `PackingLayoutOptions` |
| `CirclePackingAdvancedOptions` | `PackingAdvancedOptions` |
| `layout="topology"` | `layout="packing"` |

**If you change nothing:** importing an old class name raises `ImportError` ("CirclePackingLayout was removed in carto-flow
3.0.0; use PackingLayout."), and `layout="topology"` raises `ValueError` as an unknown layout.

## Packing topology force

`PackingAdvancedOptions` has no `topology_gate_distance`. The topology force acts on every pair of neighbors at any
distance; `topology_weight` of `PackingLayoutOptions` sets its strength.

**If you change nothing:** passing `topology_gate_distance` raises `TypeError`. Layouts differ slightly from 2.x: the
force is no longer reduced for neighbors with a gap between them.

## Coordinates of the computation

`create_flow_cartogram`, `create_voronoi_cartogram`, `create_noncontiguous_cartogram`, `partition_geometries`,
`generate_dot_density` and `compact_coverage` have the new argument `projection=`, with the default `"auto"`. Data that
is not in an equal-area projection, such as longitude and latitude or Web Mercator, is now projected before the
computation (or computed on the sphere), and the results are converted back to the coordinate system of the input.
Data in an equal-area projection, and data without a coordinate system, is computed as given. A warning says what
`"auto"` chose where that is not the coordinates as given; passing `projection=` avoids it. For data of the whole earth,
an option that the sphere method does not support, such as a ladder of grids, raises an error.

`TileLayout` with `projection="auto"` computes data that covers too much of the earth for one local projection on the
sphere, with hexagon or square tiles of a grid of the whole earth, not in the Equal Earth projection. Tile outlines are in
longitude and latitude. A tiling other than the hexagon and square, or `offset`, raises for such data: pass `projection="EPSG:8857"` for the
flat layout. Small regions spread over the earth, which would need more than the 6,000 tiles of the largest grid, are
computed in the Equal Earth projection, with a warning. See [Tiles on the sphere](how-to/globe-views.md#tiles-on-the-sphere).

```python
from carto_flow.flow_cartogram import create_flow_cartogram

# 3.0: the computation of 2.x, on the coordinates as given
cartogram = create_flow_cartogram(states, "Population", projection=None)
```

**If you change nothing:** results for data that is not equal-area differ from 2.x, with a warning, and distances in
options (buffers, tolerances) are in meters. See [Cartograms for global data](how-to/global-data.md).

## Edges and points

In 2.x every edge of the input was a straight line in the coordinates of the input, and a result had the points of the
input. With `projection=None`, and with input in an equal-area projection that `"auto"` keeps, this is unchanged.
Otherwise the edge keeps its meaning in other coordinates:

| Input | Computed | An edge of the input is | Points added along it |
|---|---|---|---|
| longitude and latitude | in a projection | the shortest path on the earth | every 25 km |
| longitude and latitude | on the sphere | the shortest path on the earth | on edges longer than 1 degree |
| another projection | in a projection or on the sphere | a straight line of the input projection | every 25 km |

The result keeps the added points, so a table from `to_geodataframe` can have several times the points of the input.

**An edge on the globe is the shortest path between its two points**, not a parallel: an edge between two points at
60 degrees north, 40 degrees of longitude apart, passes north of 60 degrees. Add points along edges that are meant to
follow a parallel before the call, for example with
[`densify_coverage`][carto_flow.geo_utils.densify_coverage].

A flow cartogram computed on the sphere exports the points of its computation, those of the cuts at longitude 180 and
at the poles, and points where straight edges would otherwise cross. Straight lines between them in longitude and latitude differ from the edges of the
cartogram where an edge is long; `line_tolerance` (meters) adds points there:

```python
world = examples.load_world()
cartogram = create_flow_cartogram(world, "pop_est", projection="sphere")
result = cartogram.to_geodataframe(line_tolerance=1000)
```

See [Flow Cartogram on the Sphere](explanations/flow-cartogram-sphere.md).

## Passing a result on

A cartogram result can be given to `create_voronoi_cartogram`, `create_symbol_cartogram`, `create_layout` and
`compact_coverage` in place of its GeoDataFrame. With `projection="auto"` the call continues in the coordinates that
the result was computed in, so nothing is converted to the coordinates of the input and back:

```python
from carto_flow import compact_coverage
from carto_flow.voronoi_cartogram import create_voronoi_cartogram

flow = create_flow_cartogram(states, "Population")
cells = create_voronoi_cartogram(flow)
symbols = smb.create_symbol_cartogram(flow, "Population")
compacted = compact_coverage(flow)
```

See [Continue from a result](how-to/global-data.md#continue-from-a-result).

`compact_coverage` takes the target areas of a flow cartogram result from its value column, not the areas that the
flow cartogram reached. Pass `flow.to_geodataframe()` to keep those, or `target_areas` to set others.

## Compaction parameters

Changes since the 2.x releases of `compact_coverage` on the main branch:

| before | 3.0 |
|---|---|
| `coast_weight`, 0 or more, default 30 | `coast_pull`, at least 0 and less than 1, default 0.6 |
| `compact_coverage(gdf, strength, coast_weight, ...)` | all parameters after `strength` are keyword-only |

A `coast_weight` of `w` is `coast_pull = w / (w + 2 * pi**2)`: 0 stays 0, 30 is 0.60 and 300 is 0.94.

## Saved flow cartograms

Files written with `Cartogram.save` by 2.x load with `Cartogram.load`. Workflows that 2.x saved with `save_workflow`
do not load; `load_workflow` raises `ValueError`, so compute them again.

## Scaling of separate landmasses

`MorphOptions.prescale_components` is replaced by `component_scaling`.

| 2.x | 3.0 |
|---|---|
| `prescale_components=True` | `component_scaling="prescale"` |
| `prescale_components=False` | `component_scaling="none"` |
| not set | not set (`None`), which behaves as `"none"` |

```python
# 2.x
options = flow.MorphOptions(prescale_components=True)
```

```python
# 3.0
from carto_flow.flow_cartogram import MorphOptions

options = MorphOptions(component_scaling="prescale")
```

`VoronoiOptions.prescale_components` keeps its name.

**Pre-scaling stops before landmasses overlap.** `component_scaling="prescale"` and
`VoronoiOptions.prescale_components` scale a shrinking landmass to its target area, and enlarge a growing one only as
far as it does not overlap another. 2.x scaled every landmass to its target area, also where landmasses then covered
each other. `component_scaling="prescale-exact"` scales to the target areas and raises `ValueError` on overlap.

**If you change nothing:** `MorphOptions(prescale_components=...)` raises `TypeError`, `copy_with(prescale_components=...)`
raises `ValueError`, and assigning the attribute raises `AttributeError`.

## Landmarks

`landmarks` takes a dict of named GeoDataFrames, and results return the same names. In 2.x the flow cartogram took one
GeoDataFrame and `get_landmarks` returned an array of geometries.

| 2.x | 3.0 |
|---|---|
| `landmarks=cities` | `landmarks={"cities": cities}` |
| `landmarks=points` (a GeoSeries) | `landmarks={"points": GeoDataFrame(geometry=points)}` |
| `cartogram.get_landmarks()` | `cartogram.landmarks["cities"]`, a GeoDataFrame |

Several sets can be given at once. A set whose name starts with an underscore is mapped like the others, but a flow
cartogram does not keep it in its history: it is only part of the input state and of the returned state.
`morph_geometries`, which takes a list of geometries, takes and returns landmarks as a list, as before.

## Symbol sizes

`size_normalization` and `size_max_value` of `create_symbol_cartogram`, `create_layout`, `prepare_layout_data` and the
presets are one option, `size_reference`: the value whose symbol fills a cell (a region of mean area, or a tile).

| 2.x | 3.0 | Result |
|---|---|---|
| `size_normalization="total"` | `size_reference="mean"` | same sizes |
| `size_normalization="max"` | `size_reference="max"` | same sizes |
| `size_max_value=v` | `size_reference=v` | a symbol of `v` fills a cell |
| neither | neither | same sizes: the default of the layout |

```python
# 2.x
carto = smb.create_symbol_cartogram(states, "Population", size_normalization="max")
```

```python
# 3.0
carto = smb.create_symbol_cartogram(states, "Population", size_reference="max", show_progress=False)

largest = states["Population"].max()
carto = smb.create_symbol_cartogram(states, "Population", size_reference=largest, show_progress=False)
```

In 2.x the sizes were scaled to the data after `size_max_value` was applied, so it only limited the values to `v` and
two datasets got the same largest symbol. To keep that effect, limit the column to `v` yourself and pass `"mean"` or
`"max"`. A number that is not positive and finite raises `ValueError`. `size_clip` applies only with a number.

`compute_symbol_sizes` takes the same `size_reference`, and `unit_size` in place of `target_max_size`:

| 2.x | 3.0 |
|---|---|
| `compute_symbol_sizes(values, scale, target_max_size=r)` | `compute_symbol_sizes(values, scale=scale, unit_size=r)` |
| `compute_symbol_sizes(values, scale, r, size_max_value=v)` | `compute_symbol_sizes(values, scale=scale, size_reference=v, unit_size=r)` |

The sizes are the same. All arguments after `values` are keyword-only, so passing one by position raises `TypeError`, as
do `target_max_size` and `size_max_value`.

A layout class of your own declares its default with `default_size_reference` (`"max"` or `"mean"`), which replaces
`default_size_normalization`.

**If you change nothing:** passing `size_normalization` or `size_max_value` raises `TypeError`. The class attribute
`default_size_normalization` is ignored.

## Removed deprecated names

| 2.x | 3.0 |
|---|---|
| `morph_gdf`, `multiresolution_morph` | `create_flow_cartogram`; a ladder is `MorphOptions(grid=LadderSpec(...))`, per-level option lists are available through `CartogramWorkflow.morph_multiresolution` |
| `Cartogram.latest` | `Cartogram.best` (the returned state) or `Cartogram.last` (the last stored snapshot) |
| `CartogramWorkflow.latest` | `CartogramWorkflow.last` |
| `History.latest()` | `History.last()`, or `History.best()` for the result of the run |

## Tilings

The tilings (`SquareTiling`, `HexagonTiling`, `TriangleTiling`, `QuadrilateralTiling`, `IsohedralTiling`) keep their
constructors and convenience classmethods, and `tactile` is no longer a dependency. What changes:

- `generate` returns a tile when it overlaps the region (bounds expanded by `margin`) with positive area. Tiles that lie
  outside the region are no longer returned, and no tile is missing at the boundary.
- The lattice is anchored at the center of the region for all tilings. The order of the tiles is not part of the interface.
- `HexagonTiling(pointy_top=False)` generates flat-top tiles.
- `TileAdjacencyType` is removed. `generate(adjacency_type=)` takes `"edge"` (default), `"vertex"` or `"vertex-only"`; a call
  that passed the former enum values as strings works.
- `TilingResult.adjacency` and `TilingResult.vertex_adjacency` are `scipy.sparse.csr_array`, not dense arrays. Use
  `adjacency[i, j]`, `adjacency.nnz` or `adjacency.toarray()`; the neighbors of tile `t` are
  `adjacency.indices[adjacency.indptr[t]:adjacency.indptr[t + 1]]`.
- `generate` has no `compute_adjacency` parameter; remove the argument.
- `generate_grid` and `compute_grid_symbol_size` are removed; `SquareTiling().generate(bounds, tile_size=...)` and
  `HexagonTiling().generate(...)` return the cells and their polygons.
- `IsohedralTiling` raises `ValueError` for edge curves that make the prototile self-intersecting, or for a curve on a
  straight (`I`) edge. Its private attributes (`_PRESETS`, `_ih`, `_type`, `_edge_curves`, `_edge_curve_modes`) are gone; the
  isotile tiling is `IsohedralTiling.isotile`.

```python
res = smb.SquareTiling().generate(tuple(states.total_bounds), tile_size=100000.0)
neighbors_of_0 = res.adjacency.indices[res.adjacency.indptr[0] : res.adjacency.indptr[1]]
print(type(res.adjacency).__name__, neighbors_of_0)
```

## Voronoi: area coefficient of variation

The area coefficient of variation is gone. The cells have their target areas after every iteration, and
a result is judged by `metrics["mean_area_error_pct"]` and `metrics["max_area_error_pct"]`.

| 2.x | 3.0 | 2.x code left in place |
|---|---|---|
| `VoronoiOptions(area_cv_tol=x)` | remove it; `tol` sets how far the points may still move when a run stops | `TypeError` |
| `metrics["initial_area_cv"]`, `metrics["final_area_cv"]` | `metrics["mean_area_error_pct"]` | `KeyError` |
| `convergence_history` as area CV | largest step of each iteration, in CRS units | silently another quantity |
| `VoronoiSnapshot.area_cv` | `VoronoiSnapshot.max_step` | `AttributeError` |

```python
# 2.x
vor.create_voronoi_cartogram(states, options=vor.VoronoiOptions(area_cv_tol=0.05))
```

```python
import carto_flow.voronoi_cartogram as vor

result = vor.create_voronoi_cartogram(states)
print(result.metrics["mean_area_error_pct"], result.convergence_history[-1])
```

## Voronoi: one method with plain settings

`create_voronoi_cartogram` has no `backend=` argument. The cell areas, the outline and the coordinates are arguments of
the function, and the remaining settings are fields of `VoronoiOptions`.

| What you want | 2.x | 3.0 |
|---|---|---|
| Equal areas | default, or `RasterBackend()` | default |
| Areas by a value | `weights="Population"` | `weights="Population"` |
| Plain Voronoi cells | `backend=ExactBackend()` | `area_control=False` |
| Elastic outline | `backend=RasterBackend(boundary=ElasticBoundary(strength=0.5))` | `elasticity=0.5` |
| Cells on the sphere | `backend=SphereBackend()` | `projection="sphere"` |
| Keep points near their start | `RasterBackend(generator_anchor=0.5)` | `VoronoiOptions(generator_anchor=0.5)` |
| Keep neighbors together | `RasterBackend(adjacency_spring=0.1)` | `VoronoiOptions(adjacency_spring=0.1)` |
| Grid of the elastic outline | `RasterBackend(resolution=300)` | `VoronoiOptions(grid_resolution=300)` |

The outline shape, `boundary="union"`, `"bbox"`, `"convex_hull"`, `"circle"` or a geometry, is unchanged.

| 2.x code left in place | 3.0 |
|---|---|
| `backend=...` | `TypeError` that names the replacements |
| `from carto_flow.voronoi_cartogram import` `RasterBackend`, `ExactBackend`, `SphereBackend`, `ElasticBoundary` | `ImportError` that names the replacement |
| `AdhesiveBoundary`, `adhesion_strength` | removed, `ImportError` |
| `RelaxationSchedule`, `relaxation`, `area_equalizer_rate`, `weight_ramp_iters`, `step_scale`, `density_smooth`, `min_boundary_points`, `stall_iterations` | internal tuning, removed with the classes |
| `VoronoiOptions(adj_min_shared_length=x)` | remove it, `TypeError` |
| `BaseField`, `RasterField`, `ExactField` | removed, `ImportError` |

`weights` with `area_control=False` raise a `ValueError`, because plain cells do not follow them. They are accepted
when `premorph` or `VoronoiOptions(prescale_components=True)` uses them to size the regions before the run.

Plain cells differ from those of `ExactBackend`: each step moves a generator to the centroid of its cell instead of past
it. After a `premorph`, where the starting layout matters most, the cells can differ considerably while being about as
even in size.

```python
# 2.x
vor.create_voronoi_cartogram(states, backend=vor.ExactBackend())
vor.create_voronoi_cartogram(states, backend=vor.RasterBackend(boundary=vor.ElasticBoundary()))
```

```python
import carto_flow.voronoi_cartogram as vor

plain = vor.create_voronoi_cartogram(states, area_control=False)
elastic = vor.create_voronoi_cartogram(states, weights="Population", elasticity=1.0)
```

## Voronoi: land distance

Land distance (`RasterBackend(distance_mode="geodesic")`) is removed. All distances are straight lines, so a cell can
take land on the other side of a bay or lake. There is no replacement. The closest in kind are plain Voronoi cells of
unequal areas, `area_control=False`, which also measure distance in a straight line.

| 2.x | 3.0 | 2.x code left in place |
|---|---|---|
| `distance_mode`, `output_resolution`, `cell_smoothing_px` | removed with `RasterBackend` | `TypeError` for `backend=` |
| `result.geodesic_debug` | removed | `AttributeError` |
| `from carto_flow.voronoi_cartogram import geodesic` | removed | `ImportError` |
| `import carto_flow.voronoi_cartogram.geodesic` | removed | `ModuleNotFoundError` |

A saved result of a run with land distance loads and plots as before, since the file holds the cells.

## New in 3.0

### GeoJSON export

Every cartogram result (`Cartogram`, `CartogramWorkflow`, `SymbolCartogram`, `VoronoiCartogram`,
`NoncontiguousCartogram`) has `to_geojson(path=None, to_wgs84=False, ...)`. The features are the rows of `to_geodataframe`,
and the remaining arguments are those of `to_geodataframe` of the result (for a `SymbolCartogram`: `source_gdf` and `level`).
With `path=None` the method returns the GeoJSON text; with a path it writes the file and returns `None`. The coordinates
stay in the CRS of the cartogram, which is written as the `crs` member (the EPSG URN, or the WKT string for a CRS without an
EPSG code); GDAL, GeoPandas and GIS software read it, and web map libraries ignore it and assume WGS 84. `to_wgs84=True`
converts the coordinates to WGS 84, as RFC 7946 requires, and writes no CRS; a web map then draws the areas in its own
projection, so they are no longer proportional to the data.

```python
import tempfile
from pathlib import Path

import carto_flow.flow_cartogram as flow

flow_carto = flow.create_flow_cartogram(states, "Population")
text = flow_carto.to_geojson()  # GeoJSON text, in the CRS of the cartogram
symbol_carto = smb.create_symbol_cartogram(states, "Population", layout="tiles", show_progress=False)
with tempfile.TemporaryDirectory() as folder:
    symbol_carto.to_geojson(Path(folder) / "symbols.geojson", to_wgs84=True)  # writes the file, returns None
    print(len(text), (Path(folder) / "symbols.geojson").stat().st_size > 0)
```

## Checklist

1. Replace `layout="grid"` and `layout="mosaic"` with `layout="tiles"`, and the layout classes and options classes with
   `TileLayout` and `TileLayoutOptions`.
2. For a mosaic call that relied on the default `morph=True`, pass `pre_morph=True`.
3. Replace `tile_size` with `tile_scale` (an area factor, default 1), and `morph` with `pre_morph`.
4. Remove `extra_tile_rings`, `min_overlap_frac`, `min_one_tile_per_region`, `hungarian_options` and the grid weights; use
   `compactness` and `components` for spare tiles and land masses.
5. Replace `show_pool`, `core_edgecolor`, `ring_edgecolor` and `pool_linewidth` with `show_allowed` and `allowed_edgecolor`;
   replace `core_tile_indices` and `pool_tile_indices` with `allowed_tile_indices`.
6. Replace `GridMetrics` and `MosaicMetrics` with `TileMetrics`, and remove imports of `SymbolShape`, `SymbolOrientation`,
   `HungarianOptions`.
7. Rename `CirclePacking*` to `Packing*` and `layout="topology"` to `layout="packing"`.
8. Replace `MorphOptions(prescale_components=True)` with `component_scaling="prescale"`.
9. Replace `find_adjacent_pairs` with `find_bordering_pairs`, and the deprecated flow-cartogram names with their replacements.
10. Check code that uses `pre_scale`, `packing` or an adjacency matrix: corner contacts no longer make neighbors.
11. Check code that uses the adjacency of a tiling: it is a sparse array.
12. Recompute stored symbol cartograms; do not reuse tile indices of 2.x.
13. Give `landmarks` as a dict of named GeoDataFrames, and take a set by its name from the result's `landmarks`.
14. Join the result of a symbol cartogram to other data by the index of the input, not by row number.
15. Remove `tol` from calls of `split`, and pass the arguments after `strategy` by name.
16. Replace `size_normalization` and `size_max_value` with `size_reference` (`"total"` is `"mean"`).
17. For longitude and latitude input, check for edges that are meant to follow a parallel, and do not rely on a result
    having the points of the input.
18. Compute saved workflows again.
19. Remove `backend=` from Voronoi calls: use `area_control=False`, `elasticity`, `projection="sphere"` and the fields of
    `VoronoiOptions`.
