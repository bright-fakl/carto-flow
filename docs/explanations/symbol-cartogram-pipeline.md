# Symbol Cartogram Pipeline

## Overview

A symbol cartogram replaces each polygon region with a proportionally-sized symbol — a circle, square, hexagon, or custom tile — whose area encodes a data value. Symbols are repositioned to avoid overlap while preserving the spatial arrangement and adjacency relationships of the original regions.

The pipeline has four stages: data preprocessing produces a `LayoutData` object from a GeoDataFrame; a layout algorithm computes symbol positions and stores them in an immutable `LayoutResult`; a `Styling` object maps symbol shape and transform decisions onto the layout; and the final `SymbolCartogram` contains the symbol geometries and quality metrics.

Source: [api.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/api.py)

```mermaid
flowchart LR
    A[GeoDataFrame] --> B["prepare_layout_data()"]
    B --> C[LayoutData]
    C --> D["Layout.compute()"]
    D --> E[LayoutResult]
    E --> F["Styling.apply()"]
    F --> G[SymbolCartogram]
    G --> H["plot() / to_geodataframe()"]
```

**Two API levels** are available. The all-in-one function `create_symbol_cartogram(gdf, size=..., ...)` runs the full pipeline in one call. The two-step API `create_layout(gdf, size=..., ...)` followed by `layout_result.style(...)` separates layout computation (expensive) from styling (fast), enabling multiple styling variations from a single computed layout.

The input is a GeoDataFrame or the result of another cartogram, for example of `create_flow_cartogram` or
`create_voronoi_cartogram`, or a `CartogramWorkflow`. A result stands for the table that its `to_geodataframe()`
returns, in the coordinate system of its input. With `projection="auto"`, a result that records the coordinates it was
computed in (`result.projection`) is continued in them, from the computed regions: on the sphere, the edges of a flow
cartogram are the shortest paths between its points. A result computed on the sphere is not continued there with a layout
or arguments that the sphere does not support, and `"auto"` then chooses from its polygons. `create_symbol_cartogram`
uses the landmarks of the result unless `landmarks` is given.

```python
flow = create_flow_cartogram(gdf, "population")
symbols = create_symbol_cartogram(flow, "population")
```

---

## Data Preprocessing

Source: [layouts/data_prep.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/data_prep.py)

`prepare_layout_data(gdf, size=None, *, tile_count=None, group_by=None, ...)` takes a GeoDataFrame
of polygon regions and returns a `LayoutData` dataclass. *N* denotes the total number of
items after any `tile_count` expansion; *G* denotes the number of input geometries.

```python
@dataclass
class LayoutData:
    positions: NDArray  # symbol centroids, shape (N, 2)
    sizes: NDArray  # area-equivalent radii, shape (N,)
    adjacency: NDArray  # adjacency matrix, shape (N, N)
    bounds: tuple  # geographic bounding box
    mean_area: float  # mean input geometry area
    source_gdf: gpd.GeoDataFrame
    valid_mask: NDArray | None  # bool mask identifying non-null rows in source_gdf
    geometry_positions: NDArray | None  # G-level centroids before tile_count expansion, shape (G, 2)
    source_indices: NDArray | None  # maps each of the N items to its source row index (0..G-1)
    group_ids: NDArray | None  # integer group label per item, shape (N,)
    group_ids_G: NDArray | None  # user grouping per geometry, shape (G,); set only by group_by
    user_adjacency: bool  # adjacency was supplied through create_layout(adjacency=...)
    projection: str | None  # "sphere" with create_layout(projection="sphere")
```

With `projection="sphere"` (packing, centroid and tile layouts) the regions are read on the sphere, where edges between
longitude and latitude vertices are shortest paths, those longer than 1 degree getting points along them. Areas are
the areas on the earth, the positions are unit vectors of the centroid of every region (for point input, the points,
whose neighbors are the great-circle Gabriel graph limited to the boundary), and neighbors are found along the outlines
by great-circle distance, so longitude 180 and the poles are places like any other. The layout measures distances along the sphere. Styled symbols are drawn in the
equal-area projection centered on each of them and converted to longitude and latitude. See
[Draw Cartograms on a Globe](../how-to/globe-views.md#symbols-on-the-sphere).

### Symbol Sizes

`compute_symbol_sizes(values, *, scale, size_reference, unit_size, size_clip)` converts data values to area-equivalent radii (the radius such that circle area = π × radius² is proportional to the value). Three scaling modes:

| Mode | Relationship | Use case |
|------|-------------|----------|
| `"sqrt"` (default) | area ∝ value | Perceptually accurate for cartograms |
| `"linear"` | radius ∝ value | Visual size grows linearly |
| `"log"` | log(1 + value) | Compresses highly skewed distributions |

The value named by `size_reference` gets the radius `unit_size` (default 1; with `"mean"` the mean symbol area is that of
this radius). In the pipeline `unit_size` is the radius of a cell, so `size_reference` names the value whose symbol fills
a cell and fixes the absolute scale of the symbols against the input geometries. A cell has the mean geometry area (with
`tile_count`, the total area divided by the number of tiles; for points, the area of the boundary divided by the number
of points); in the tiles layout it is a tile.

| `size_reference` | Symbol that fills a cell | Fraction of the total geometry area covered |
|------------------|--------------------------|---------------------------------------------|
| `"mean"` | symbol areas add up to the cell areas; under `"sqrt"`, the mean value | 1, whatever the data |
| `"max"` | the largest value | mean(value) / max(value) under the `"sqrt"` scale |
| a number | that value | depends on the data |

Under `"max"` the covered fraction follows the skew of the sizing column: a column whose mean is a sixth of its maximum leaves five sixths of the map empty, and a uniform column fills it.

The factor is global, so it never changes the size *ratios* between symbols — only the scale of the whole set. Layouts that place symbols by their radii (circle packing, centroid, flow density) therefore lay out a differently sized set of symbols for each reference. The tiles layout reacts differently: its tile area is the total geometry area divided by the number of tiles, whatever the symbol sizes, so the reference does not change the lattice or the arrangement. It sets only the area of each symbol relative to its tile: under `"max"` the largest symbol fills its tile, and under `"mean"` the symbol areas sum to the total geometry area, so when the sizes differ the largest symbols are larger than their tiles.

Because of that, the default is per layout: the tiles layout defaults to `"max"`, which fills the largest tile with the largest symbol, and every other layout defaults to `"mean"`. Passing `size_reference` explicitly overrides the layout's default.

#### One scale for several cartograms

`"max"` and `"mean"` take the factor from the data, so two datasets get their largest or summed symbol area whatever
their values are. A number takes it from that value instead: on the same geometries a value then has the same symbol
size in every cartogram.

```python
largest = max(gdf["population_2000"].max(), gdf["population_2020"].max())
a = create_symbol_cartogram(gdf, "population_2000", size_reference=largest)
b = create_symbol_cartogram(gdf, "population_2020", size_reference=largest)
```

A value above the number gets the symbol of the number, or with `size_clip=False` a larger one. The scale differs
between maps in these cases, because the area of a cell differs:

- other geometries, or the same regions in another projection with other areas;
- with `tile_count`, rows without a value, which are left out of the area of a tile;
- another total of `tile_count`, which changes the area of a tile;
- point input with another boundary or another number of points.

`result.style(scale=...)` and the `tile_scale` of the tiles layout scale the symbols further, so give them the same value
for all maps.

A zero data value is valid and gives a symbol of zero size. Every layout keeps
that symbol as a row of the result, aligned with the input GeoDataFrame, and
renders it as a zero-area geometry. A zero-size symbol has no extent, so it
cannot overlap a neighbor and cannot be pushed apart from one; quantities that
a layout measures in units of symbol size (a separation relative to the target
separation, a displacement relative to the symbol radius) are undefined for it
and are left out of the averages the layout reports.

When *every* value is zero there is no size scale at all. The force-based
layouts have nothing to place and leave every symbol at its geometry centroid;
the lattice layouts still assign tiles, using the mean geometry area as the
cell size in place of the largest symbol.

### Adjacency Matrix

`compute_adjacency(gdf, mode, distance_tolerance)` builds a symmetric or asymmetric matrix from polygon boundary relationships. Two regions are neighbors when their boundaries run alongside each other for more than 5% of the mean region diameter (the diameter of the circle with the mean region area), the same test the tiles layout uses; corner touches and straits do not count. `distance_tolerance` is the width of the buffer around each boundary (default: 1% of the mean region diameter) and handles small gaps common in real-world boundary data.

| Mode | Formula | Property |
|------|---------|---------|
| `"binary"` | 1 if shared boundary, else 0 | Symmetric |
| `"weighted"` | w[i,j] = shared\_length / perimeter[i] | Asymmetric |
| `"area_weighted"` | w[i,j] = area[j] / Σ neighbor\_areas[i] | Rows sum to 1 |

The adjacency matrix is used by layout algorithms to keep geographically adjacent symbols close together.

### Tile Count and Group By

Two mutually exclusive parameters alter how input rows are expanded into layout items:

**`tile_count`** (column name, integer values): each region *g* is expanded into
`tile_count[g]` separate items that will each be assigned to a distinct tile.
`LayoutData.source_indices` maps each item back to its origin row *g*.
`LayoutData.geometry_positions` holds the *G* original centroids before expansion
and is used to seed the initial tile assignment.

**`group_by`** (column name): attaches an integer `group_ids` label to each item
so that group-level styling overrides and `to_geodataframe(level="group")` can
aggregate symbols by group. It also sets `group_ids_G`, the same labels at
geometry level, for layouts that group geometries rather than symbols (tiles).
Only layouts whose placement honors the grouping accept it: each layout class
declares this with the `supports_group_by` class attribute, and `create_layout`
raises `ValueError` for the others rather than silently placing symbols as if
no grouping had been given.
A layout that accepts the grouping can still be configured so that it reads the
labels and places symbols exactly as it would without them, and each such layout
warns rather than staying silent: `packing` when `group_weight` is 0.0, its
default, because the pull toward the group centroid is then switched off; and
`flow_density` when `cross_group_pull_scale` is 1.0, its default, because
cross-group pairs are then pulled together exactly like within-group pairs.
In both cases the warning names the option to set.

`cross_group_pull_scale` attenuates the cross-group *pull*; it does not isolate
groups. The field is global — one multiplier applied to every cross-group pair —
and the density field that drives advection is built from all pairs at once and
covers the whole domain, so at `cross_group_pull_scale=0` groups still push on
each other and still interact through the shared field geometry.
`FlowDensityLayout` also converges on the *mean* nearest-neighbor spacing error,
so a converged result can still contain individual overlapping pairs.
`tile_count` cannot be combined with `group_by`, so it leaves `group_ids_G` as
`None` and `group_ids` simply records which geometry each tile came from.
`None` means *each geometry is its own group* rather than *no grouping*: the
tiles layout still keeps each geometry's tiles together.

`size` and `tile_count` address different questions: `size` controls *how large* each
symbol is; `tile_count` controls *how many* symbols represent each region.

---

## Layout System

Source: [layouts/](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/), [layouts/layout_result.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/layouts/layout_result.py)

### Layout ABC

`Layout` is an abstract base class with one method:

```python
class Layout(ABC):
    @abstractmethod
    def compute(self, data: LayoutData, ...) -> LayoutResult: ...
```

Four concrete implementations are registered under string keys and can be selected by name:

| String key | Class | Description |
|-----------|-------|-------------|
| `"packing"` | `PackingLayout` | Two-stage force-based simulation with contact constraints; good topology preservation. The default. `shape="square"` packs axis-aligned squares that touch along flat edges, and `shape="rectangle"` with `aspect=` rectangles of one width / height ratio (`"square"` is the aspect 1). |
| `"flow_density"` | `FlowDensityLayout` | Gaussian density-field flow advection; covers full domain without background sink |
| `"tiles"` | `TileLayout` | Assignment of regions to the tiles of a regular lattice: one tile per region, exactly `tile_count` tiles per region, or one block of tiles for each group of regions (`group_by`); optional flow-morphing pre-step (`pre_morph`) |
| `"centroid"` | `CentroidLayout` | Symbol at centroid; optional local overlap removal; `shape="square"` separates axis-aligned squares so that their edges can touch, and `shape="rectangle"` with `aspect=` rectangles of one width / height ratio (`"square"` is the aspect 1) |

The centroid and packing layouts take the shape of the symbols they separate: `shape="circle"` (default), `"square"` or `"rectangle"`. A rectangle has the area of the circle it replaces and the width / height ratio `aspect`, an argument of `create_layout` (default 1; `Layout.supports_aspect` says which layouts take it). `aspect` is a number for all symbols, or gives one ratio per region: the name of a column, an array with one ratio per row, or a ratio derived from the polygon of each region (`"geometry"`: bounding box of the largest polygon, `"bbox"`: bounding box of the whole region and `"moments"`: spread of the area along x and y, the last two clipped to 1/3 to 3). The area of every rectangle still follows the value; the ratios are input data, not optimized by the layout. The result keeps them as `LayoutResult.aspects` (None when all symbols share one ratio) and draws each region with its own `RectangleSymbol`. The ratios derived from the polygons need polygon input and raise for point input. `"square"` is the rectangle with the aspect 1 under its own name, and circles have no aspect: an `aspect` other than 1 raises for both. Squares and rectangles are pushed apart along a coordinate axis by default; the option `push_rule` chooses the axis with the smaller penetration (`"axis_min"`) or the line between the centers (`"line"`) instead. On the sphere squares and rectangles are north-up where they are, and overlaps between them are found approximately; see [Globe views](../how-to/globe-views.md).

Algorithm details are in the [Circle Packing Layout Algorithm](symbol-cartogram-circle-packing.md), [Flow Density Layout Algorithm](symbol-cartogram-flow-density-layout.md), and [Tile Layout Algorithm](symbol-cartogram-tile-layout.md) explanations.

### LayoutResult

`LayoutResult` is an immutable dataclass produced by every layout algorithm:

```python
@dataclass
class LayoutResult:
    canonical_symbol: Symbol
    transforms: list[Transform]  # one per region
    base_size: float
    positions: NDArray
    sizes: NDArray
    adjacency: NDArray
    bounds: tuple
    crs: str | None
    algorithm_info: dict
    simulation_history: SimulationHistory | None
    metrics: AlgorithmMetrics | None
```

`metrics` holds final scalar summaries common to all force-based layouts (`converged`, `iterations`, `final_overlaps`) plus an algorithm-specific subobject (`PackingMetrics` or `FlowDensityMetrics`). Convenience properties `result.converged`, `result.iterations`, and `result.overlaps` delegate to `metrics` and `simulation_history` respectively.

`simulation_history` holds per-iteration arrays. Its `algorithm` field is a typed subobject: `PackingHistory` (drift, jitter, drift_rate) or `FlowDensityHistory` (mean and max NN errors).

Immutability ensures the computed positions are never modified after the layout runs, making it safe to apply multiple styling configurations to the same result.

`LayoutResult.serialize()` / `LayoutResult.from_serialized()` round-trip to JSON, allowing the expensive computation to be saved and reloaded.

### Transform

Each region's placement is captured in a frozen `Transform` dataclass:

```python
@dataclass(frozen=True)
class Transform:
    position: tuple[float, float]  # symbol center (x, y)
    rotation: float  # radians
    scale: float  # multiplier relative to base_size
    reflection: bool  # vertical axis flip
```

`transform.compose(other)` chains two transforms — used internally when the tiling geometry has its own rotation or reflection.

---

## Styling System

Source: [styling.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/styling.py), [symbols.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/symbols.py)

`Styling` collects symbol shape, transform overrides, and fit-mode decisions. `styling.apply(layout_result)` maps these decisions onto the transforms in a `LayoutResult` to produce a `SymbolCartogram`. The layout itself is not re-run.

### Symbols

`Symbol` is an abstract base class that defines a shape in the unit square [−0.5, 0.5]² via `unit_polygon()`. Concrete symbols:

| String alias | Class | Notes |
|-------------|-------|-------|
| `"circle"` | `CircleSymbol` | Inscribed radius = 0.5 |
| `"square"` | `SquareSymbol` | Axis-aligned |
| — | `RectangleSymbol` | Axis-aligned, area 1, width / height = `aspect`; the canonical symbol of the layouts with `shape="rectangle"`, or one per region when the ratios differ (`LayoutResult.symbol_of(i)`) |
| `"hexagon"` | `HexagonSymbol` | `pointy_top` parameter |
| `"triangle"` | `TriangleSymbol` | `pointing_up` parameter |
| `"diamond"` | `DiamondSymbol` | Square rotated 45° |
| `"pentagon"` | `PentagonSymbol` | `pointy_top` parameter |
| `"star"` | `StarSymbol` | `n_points`, `inner_radius_ratio` parameters |
| — | `IsohedralTileSymbol` | For tiling-based shapes |

Custom symbols subclass `Symbol` and implement `unit_polygon()`.

### Per-Geometry Overrides

`set_symbol()`, `transform()`, and `set_params()` each accept three targeting forms:

```python
# All regions
styling.set_symbol("hexagon")

# By index list
styling.set_symbol("square", indices=[0, 1, 2])

# By boolean mask
styling.set_symbol("circle", mask=(gdf["region"] == "West").values)

# Per-region positional array
styling.set_symbol(["circle", "hexagon", "square", ...])
```

The fluent API supports method chaining: `Styling().set_symbol("hexagon").transform(scale=0.9)`.

### Per-Group Overrides

When `group_by` was used at layout time, each item has a `group_ids` entry that `Styling`
can target with three group-level methods. Group overrides take precedence over the global
default but are overridden by per-geometry settings:

```python
styling = (
    Styling(symbol="hexagon")  # global default
    .set_group_symbol("circle", group_indices=[0, 3])  # groups 0 and 3 use circles
    .group_transform(scale=0.7, group_indices=[1])  # group 1 scaled down
    .set_group_params({"pointy_top": False}, group_indices=[2])  # HexagonSymbol param
)
```

Resolution order: per-geometry > per-group > global > canonical symbol.

### FitMode

`FitMode` controls how the styled symbol is scaled into its canonical slot:

| Mode | Behavior |
|------|---------|
| `INSIDE` (default) | Symbol is guaranteed inside the tile boundary; centered |
| `AREA` | Symbol area equals tile area; may extend outside boundary |
| `FILL` | Maximizes symbol size while staying inside; center may shift (requires SciPy) |

---

## SymbolCartogram Result

Source: [result.py](https://github.com/bright-fakl/carto-flow/blob/main/src/carto_flow/symbol_cartogram/result.py)

`SymbolCartogram` is the final result object returned by the pipeline.

### Fields

- **`symbols`**: GeoDataFrame with one row per region. Internal columns: `_symbol_x`, `_symbol_y`, `_symbol_size`, `_displacement`, `original_index`.
- **`status`**: `CONVERGED` (convergence criterion met), `COMPLETED` (max iterations reached), or `ORIGINAL` (no layout run).
- **`metrics`**: dict with `displacement_mean`, `displacement_max`, `displacement_std`, `topology_preservation` (fraction of adjacencies preserved), `iterations`, `n_skipped`.
- **`simulation_history`**: optional `SimulationHistory` with per-iteration diagnostics (positions, overlaps, convergence metrics).
- **`layout_result`**: the `LayoutResult` from which this cartogram was produced.
- **`styling`**: the `Styling` configuration applied.

### Methods

**`restyle(styling=None, **kwargs)`** creates a new `SymbolCartogram` with different styling without re-running the layout. Requires `layout_result` to be present.

A tile cartogram (`layout="tiles"`, or loaded with `from_tilegram`) also takes new symbol sizes and a new gap. `size`, `size_scale`, `size_reference` and `size_clip` are those of `create_symbol_cartogram`, and `spacing` is that of `TileLayout`:

```python
cartogram = create_symbol_cartogram(gdf, "population", layout="tiles")
resized = cartogram.restyle(size="gdp", size_scale="linear", spacing=0.2)
```

A given argument replaces the earlier setting and the others stay. The tiles of every region stay, and only the symbols are drawn again. In the other layouts the sizes decide the positions, so these arguments raise `ValueError`; `Styling` and `restyle(scale=...)` work on every cartogram.

With `pre_scale=True`, or `point_shapes="disk"` for points, the sizes also shape the arrangement when the cartogram is created. After `restyle` the arrangement still reflects the settings of that time, and creating the cartogram again with the new settings may place the tiles differently.

**`to_geodataframe(source_gdf=None, level="tile")`** exports the symbols as a GeoDataFrame.
`level="tile"` (default) returns one row per symbol tile.
`level="group"` requires `group_by` to have been set; returns one row per group with union geometry and a `tile_count` column.

**`get_displacement_vectors()`** returns an (n, 2) array of displacement vectors from original centroids to final symbol centers.

**`plot(...)`** plots the symbol cartogram with data-driven styling options. Covered in the [Style Symbol Cartograms](../how-to/style-symbols-by-category.ipynb) how-to.
