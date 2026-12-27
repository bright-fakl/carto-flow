# Draw Cartograms on a Globe

[`plot_globe`][carto_flow.globe.plot_globe] draws any carto-flow result, or any GeoDataFrame, as a globe seen from far
away. It converts the coordinates to longitude and latitude, cuts off the far side, and does not draw the cuts of
polygons at longitude 180 as borders.

```python
from carto_flow import create_flow_cartogram, plot_globe
from carto_flow.data import load_world

world = load_world()
cartogram = create_flow_cartogram(world, "pop_est")  # computed on the sphere

plot_globe(cartogram, "pop_est", view=(20, 10))
```

- `facecolor` (the second argument) is a column, a color or one number per region, as in the other plot functions. For
  a flow cartogram, `"errors_pct"` and `"density"` work too.
- `view` is the point at the center, as `(longitude, latitude)` or as [geometries to center on](#centering-the-view).
  Without it, the view faces the middle of the data.
- The color scale comes from all regions, so it stays the same when the view changes.

## Centering the view

`view` also takes a geometry, a GeoSeries or a GeoDataFrame and puts its center on the sphere in the middle, weighted
by the size of its parts. `to_globe_html` takes the same values.

```python
world = load_world()

plot_globe(cartogram, "pop_est", view=world[world.name == "Kenya"])
plot_globe(cartogram, "pop_est", view=world[world.continent == "South America"])
```

- A geometry without a coordinate system is taken as longitude and latitude. Projected data is converted.
- A `ValueError` is raised for data without geometry, and for geometries without a center: those that cover more than
  half of the earth, such as the whole earth, or that lie on opposite sides of it.

## Plot functions on a globe

The globe functions, `plot_globe` and `to_globe_html`, take `view=`. The other map plot functions take `projection=`,
and draw a globe with the orthographic coordinate system that [`orthographic`][carto_flow.globe.orthographic] returns
for a center, given as `view`.

```python
from carto_flow import orthographic

kenya = orthographic(world[world.name == "Kenya"])

cartogram.plot(projection=kenya)
cartogram.plot(projection=orthographic((20, 30)))
```

- Shapes are cut off at the horizon. Points and labels behind it are not drawn.
- An orthographic projection is not equal-area: areas shrink toward the edge of the globe.
- The plot has the options of the flat map and no ocean or graticule, except for
  [tiles on the sphere](#tiles-on-the-sphere).
- Animations keep the vertices of the shapes: those behind the horizon are moved onto it.

## A globe that turns

[`to_globe_html`][carto_flow.globe.to_globe_html] makes one HTML file with a globe that turns by dragging, zooms with
the wheel and shows the values of a region on pointing at it. A notebook shows it inline.

```python
from carto_flow import to_globe_html

to_globe_html(cartogram, "globe.html", "pop_est", norm="log", title="Population", tooltip=["name", "pop_est"])
```

The data is in the file. The d3 library is loaded from `cdn.jsdelivr.net`, so showing the page needs network access.

## Animating a cartogram on a globe

[`animate_globe`][carto_flow.animate_globe] animates a flow cartogram with snapshots, a Voronoi cartogram with a
recorded history, or a list of keyframes, on a globe seen from a fixed or a turning point of view.

```python
from carto_flow import animate_globe, create_flow_cartogram
from carto_flow.flow_cartogram import MorphOptions
from carto_flow.flow_cartogram.animation import save_animation

cartogram = create_flow_cartogram(world, "pop_est", options=MorphOptions(snapshot_every=10))

fixed = animate_globe(cartogram, view=(70, 20), interpolation="linear")
turning = animate_globe(cartogram, view=((-60, -10), (110, 30)), interpolation="linear")
save_animation(turning, "turning.gif")
```

- `view` is one place, or a start and an end to turn between. A place is `(longitude, latitude)` or geometries to center
  on. A turn goes the shorter way around the earth, at constant speed, from the first frame to the last.
- Each frame is interpolated in the coordinates of the computation, then converted to the view and cut at the horizon.
  Landmarks and displacement coordinates are drawn as in the map animations.
- The other arguments are those of
  [`animate_morph_history`][carto_flow.flow_cartogram.animation.animate_morph_history],
  [`animate_voronoi_history`][carto_flow.voronoi_cartogram.animation.animate_voronoi_history] or
  [`animate_geometry_keyframes`][carto_flow.flow_cartogram.animation.animate_geometry_keyframes].
- A Voronoi cartogram records its history only when it is computed in a projected system, not on the sphere. Its
  animation has one frame per recorded iteration.

The gallery has an example with both views.

## Which results can be drawn

The data needs a coordinate system. A projected result is converted with
[`to_lonlat`][carto_flow.geo_utils.to_lonlat], which keeps areas.

**One continent or country.** Every cartogram type works. Symbol cartograms do not select a projection,
so this example projects the data to a Lambert azimuthal equal-area projection centered on it
(`equal_area_crs("laea", data=...)` finds the center); the other functions would also do this themselves
(see [`projection=`](global-data.md#the-projection-argument)).

```python
from carto_flow.geo_utils import equal_area_crs

africa = load_world().query("continent == 'Africa'")
africa = africa.to_crs(equal_area_crs("laea", data=africa))
```

Each of these results can be drawn:

```python
from carto_flow import compact_coverage, create_symbol_cartogram, partition_geometries
from carto_flow.noncontiguous_cartogram import create_noncontiguous_cartogram
from carto_flow.proportional_cartogram import generate_dot_density
from carto_flow.voronoi_cartogram import create_voronoi_cartogram

flow = create_flow_cartogram(africa, "pop_est")
noncontiguous = create_noncontiguous_cartogram(africa, "pop_est")
voronoi = create_voronoi_cartogram(africa, weights="pop_est")
symbols = create_symbol_cartogram(africa, "pop_est")
tiles = create_symbol_cartogram(africa, "pop_est", layout="tiles")
parts = partition_geometries(africa.assign(share=0.4), "share")
dots = generate_dot_density(africa, "pop_est", n_dots=1000)
compacted = compact_coverage(africa)

for result in (flow, noncontiguous, voronoi, symbols, tiles, parts.set_geometry("geometry_share"), compacted):
    plot_globe(result)

# dots are points: draw them over the regions
plot_globe(dots, "crimson", ax=plot_globe(africa, "#d9d9d9").ax, markersize=1)
```

**The whole earth.** With the default `projection="auto"`, the flow and Voronoi cartograms and the compaction of
data that covers the earth are computed on the sphere, and the noncontiguous cartogram, partitions and dot density
maps treat each region in its own projection (see [Cartograms for Global Data](global-data.md#the-whole-earth)).
Symbol cartograms of the whole earth are placed on the sphere ([below](#symbols-on-the-sphere)).

```python
compacted_world = compact_coverage(load_world())

plot_globe(compacted_world, "#9ecae1", view=(20, 10))
```

Voronoi cells on the sphere reach across longitude 180 and the poles, and their boundaries are great-circle arcs. With
the default `boundary="union"` they are clipped to the land, with `boundary="bbox"` they cover the whole earth.

```python
cells = create_voronoi_cartogram(load_world(), weights="pop_est")

plot_globe(cells, "pop_est", view=(90, 25))
```

The cells tile the land. When landmasses that do not touch have other shares of the weight than of the land, some cells
have to take land across the water, and the areas can be missed. Morph the regions first: `premorph=True` runs the flow
cartogram on the sphere and the cells start from the morphed regions.

```python
world = load_world()
world = world[~world.continent.isin(["Antarctica", "Seven seas (open ocean)"])]
continents = world[["continent", "pop_est", "geometry"]].dissolve("continent", aggfunc="sum").reset_index()
cells = create_voronoi_cartogram(continents, weights="pop_est", projection="sphere", premorph=True)
```

A cell that shares no boundary with another, such as that of an island, has the area of its morphed region, so it is only
as accurate as the morph. A region much smaller than a cell of the morph grid keeps too much area. The grid covers the
whole earth: for data that covers a small part of it, pass a finer one, as in `premorph=MorphOptions(grid=1024)`.

## Symbols on the sphere

`projection="sphere"`, which the default `"auto"` chooses for data of the whole earth, places the symbols on the
sphere, for the packing layout (the default), the centroid layout and the tile layout
([below](#tiles-on-the-sphere)). Overlaps are removed with great-circle distances, so regions on both sides of
longitude 180 and across a pole are neighbors. Each symbol is drawn in the equal-area projection centered on it, so it keeps its shape and area at
every latitude.

```python
from carto_flow import create_symbol_cartogram

symbols = create_symbol_cartogram(load_world(), "pop_est", projection="sphere")

plot_globe(symbols, "pop_est", view=(90, 25))
```

Points, such as cities, are input as well. The positions are the points. Without a `boundary` the symbols cover the
whole earth; a `boundary` polygon restricts the area and sets the scale of the symbols. Two points are neighbors when
no other point lies in the spherical disk that has the great-circle arc between them as its diameter and the arc lies
in the boundary, so points on either side of longitude 180 or of a pole are neighbors where their arc is shortest. See
[Symbol Cartograms of Points](point-input.md).

```python
from carto_flow.data import load_sample_cities

cities = create_symbol_cartogram(load_sample_cities(), "pop_max", projection="sphere", size_reference="max")

plot_globe(cities, "pop_max", view=(90, 25))
```

Symbols sized for the whole earth cover a large part of it. With similar sizes they cannot be separated and a
`UserWarning` reports the overlapping pairs.

- The input needs a coordinate system. `to_geodataframe()` returns the coordinate system of the input;
  `symbols.symbols` is in longitude and latitude, split at longitude 180; `_symbol_x` and `_symbol_y` are longitude and
  latitude, `_symbol_size` and `_displacement` are meters.
- `plot()` draws the symbols in Equal Earth, which keeps their areas but not their shapes; `plot_globe` shows the
  shapes of the symbols in the middle of the view.
- `PackingLayout`: `compactness` pulls each symbol along the great circle toward the area-weighted mean direction of
  the symbols, as it pulls toward the weighted centroid in the plane. If the symbols surround the sphere, their mean
  has no direction (its length is below 0.1); a `UserWarning` is issued and `compactness` has no effect.
- `PackingLayout`: `expansion` multiplies the arc of every symbol from that mean direction. If the symbols do not lie
  within a hemisphere around it, as on a map of the world, `expansion` has no effect. With the default `None` this is
  silent; a number above 0 gives a `UserWarning`.
- `shape="square"` and `shape="rectangle"` draw each symbol north-up in the equal-area projection centered on it.
  Symbols that are far apart in longitude at high latitudes are therefore turned against each other, and in a flat
  map with one center they look tilted. Overlaps are found in a flat approximation per pair, along the great circle
  between the two symbols: symbols that are large compared to the earth have curved sides and can overlap slightly,
  mostly with `spacing` near 0. The layout measures distances on a sphere and draws on the ellipsoid, which differ by
  up to 0.6 %, so boxes are kept that fraction of their size farther apart; their drawn sizes are not changed. `aspect="geometry"`, `"bbox"` and `"moments"` read each region in the equal-area
  projection centered on it. Boxes take longer to place than circles.
- `pre_scale`, `save_history` with the centroid layout, and the flow density layout raise
  a `ValueError`, and so does a symbol that would cover more than a hemisphere. With `"auto"`, the flow density
  layout uses the Equal Earth projection, with a warning; the arguments still raise for data computed on the sphere.
- `adjacency_mode` applies to regions that touch across longitude 180 as it does elsewhere.
- `distance_tolerance` is in meters.
- The packing layout compares all pairs of symbols; its run time grows with the square of their number.

## Tiles on the sphere

The tile layout gives every region one tile of a grid of the whole earth, with `projection="sphere"` and with the
default `"auto"` for data of the whole earth. `tiling` is `"hexagon"` (default) or `"square"`.

```python
tiles = create_symbol_cartogram(load_world(), "pop_est", layout="tiles")

plot_globe(tiles, "pop_est", view=(90, 25))
```

- The hexagon grid is the dual of a subdivision of the icosahedron. It has `10 * (m * m + m * n + n * n) + 2` tiles for
  whole numbers `m >= n >= 0`: 12 pentagons, with one centered on each pole, and hexagons. The tiles cover the earth with
  edges along great circles. The areas are not exactly equal: the largest tile has up to 105 percent of the mean area
  and the smallest 70 to 100 percent, less for larger grids.
- The square grid is a cube sphere with `6 * k * k` tiles for a whole number `k`: the faces of a cube, each cut into `k`
  by `k` four-sided tiles, with a pole in the middle of two of them. The tiles have 95 to 101 percent of the mean area.
  Neighbors share an edge, as on a flat map. At the 8 corners of the cube, at latitudes 35 north and south and
  longitudes 45 and 135 east and west, three tiles meet instead of four. Tiles are not all upright: around the poles
  they are turned by up to 45 degrees. `tiles.restyle(symbol="square")` draws squares that are north-up.
- `tile_scale` sets the size of the tiles as in the plane. The grid has the fewest tiles that is at least one per region
  and at least the number of tiles of that area that the earth holds, so the tile count changes in steps and a tile can
  be smaller than `tile_scale` asks for. The grid covers the whole earth and the tile size follows the mean area of
  the regions, so regions that cover only a small part of the earth need a grid of more than 6,000 tiles (5,766 square
  tiles). With `projection="sphere"` they raise a `ValueError`. With `"auto"`, regions in one part of the earth are
  computed in a local equal-area projection, and small regions spread over the earth in the Equal Earth projection, with a
  warning. A larger `tile_scale` gives fewer, larger tiles, with more space between regions.
- `rotation` turns the grid about the polar axis. The grid has no other orientation: the pentagons of the hexagon grid
  and the corners of the cube keep their latitudes.
- Regions are assigned to tiles as in the plane, from great-circle distances, with neighbors across longitude 180 and
  the coast term, but without the push along straight lines of the lattice.
- `layout_result.tiles_gdf` holds the used tiles and `layout_result.regions_gdf` the tile of every region, in longitude
  and latitude and split at longitude 180. Each symbol is drawn in the equal-area projection centered on its tile.
- `tile_count`, `group_by`, `compactness`, `components`, `pre_morph` and point input work as in the plane, where
  `pre_morph` raises for points as well. `offset`, a tiling other than the hexagon and square and `pre_scale` raise a
  `ValueError`, also with `"auto"` for data of the whole earth; pass `projection="EPSG:8857"` for a flat layout with
  them.
- `to_tilegram` writes a [sphere lattice](../explanations/tilegram-format.md#sphere-lattice) with every tile of the grid;
  `apply_tilegram` and `from_tilegram` read it.
- `plot_tiling` draws every tile of the grid, used or not, in Equal Earth, with the symbols on top. It takes the
  `projection` argument of `plot()`.

With an orthographic `projection`, `plot_tiling` draws a globe: ocean, graticule, and tiles and symbols cut off at the
horizon.

```python
tiles.plot_tiling(projection=orthographic((20, 30)))
tiles.plot_tiling(projection=orthographic(world[world.name == "Kenya"]), facecolor="pop_est")
```

## Layers

A second call on the same axes draws on the same globe, above everything drawn before, borders included. For example,
dots over the regions:

```python
from carto_flow.proportional_cartogram import generate_dot_density

dots = generate_dot_density(world, "pop_est", n_dots=2000)

globe = plot_globe(world, "#d9d9d9", view=(100, 30))
plot_globe(dots, "crimson", ax=globe.ax, markersize=1)
```

For partitions, select the geometry column to draw, for example `parts.set_geometry("geometry_share")`.
