# Symbol Cartograms of Points

`create_symbol_cartogram` and `create_layout` take points instead of polygons. The area the symbols fill is the
`boundary`, for example the outline of the country the points lie in.

```python
import geopandas as gpd

from carto_flow.symbol_cartogram import create_symbol_cartogram

stations = gpd.read_file("stations.gpkg")   # points, with a column "riders"
country = gpd.read_file("country.gpkg")     # the outline

cartogram = create_symbol_cartogram(stations, "riders", layout="packing", boundary=country)
```

## What the layouts use

- **Positions** are the points. A symbol is placed as near its point as the other symbols allow.
- **Neighbors** are the pairs of points joined by an edge of the Gabriel graph that lies in the boundary. Two points
  are joined when no other point is in the disk on the segment between them. The result has binary neighbors only
  (`adjacency_mode="binary"`).
- **Size** is set by the size column, the `size_scale` function and `size_normalization`, with the area of the boundary
  and the number of points as the reference: with `"total"` (the default of the packing, centroid and flow-density
  layouts) the symbols together cover the boundary, with `"max"` (the default of the tiles layout) the largest symbol has
  the area of the boundary divided by the number of points. The areas of regions between points play no part, nor do
  they in `collapse_group`, which weights by the symbol areas.

Points outside the boundary and rows without a value of the size column are left out, with a warning.

## Polygons of the points

The centroid, packing and flow-density layouts use the positions, the neighbors and the sizes only. A layout that
divides the boundary into regions, the tiles layout, reads one polygon per point; it declares this with its class
attribute `needs_point_polygons`. The option `point_shapes` of `create_symbol_cartogram` and `create_layout` picks the
kind of polygon for such a layout, and raises for a layout that reads none.

| value    | polygon of a point                                                      |
| -------- | ----------------------------------------------------------------------- |
| `"cell"` | the part of the boundary that is closer to the point than to any other  |
| `"disk"` | a disk centered on the point, with the area of the symbols of the point |

`"cell"` is the default: the cells fill the boundary. A disk has the size of the symbols, so it follows
`size_normalization`: with `"total"` the disks together have the area of the boundary, with `"max"` the largest has the
area of the boundary divided by the number of points. The tile size is the area of the boundary divided by the number
of tiles in both cases.

```python
cartogram = create_symbol_cartogram(
    stations, "riders", layout="tiles", boundary=country, point_shapes="disk"
)
```

## Points on the sphere

With `projection="sphere"` (the packing and centroid layouts), or `"auto"` for points spread over the earth, the
points are in longitude and latitude and `boundary` is optional: the default is the whole earth, and `"auto"` chooses
from the extent of the boundary, or of the points without one. Everything above holds with great circles in place of
straight lines and areas on the earth:

- The area the symbols cover is the area of the boundary on the earth.
- Two points are neighbors when no other point lies in the spherical disk that has the great-circle arc between them
  as its diameter, and the arc lies in the boundary.
- `"cell"` is the part of the boundary that is closer along a great circle to the point than to any other, and `"disk"`
  is a spherical cap with the area of the symbols of the point.

```python
from carto_flow.data import load_sample_cities

cities = create_symbol_cartogram(load_sample_cities(), "pop_max", projection="sphere", size_normalization="max")
```

One point with the whole earth as the boundary raises `ValueError`. With the whole earth as the boundary the symbols
cover it, so symbols of similar sizes overlap and a `UserWarning` reports the pairs; `size_normalization="max"` or a
boundary of a smaller area gives smaller symbols. The tiles layout has no sphere mode.

## Symbol size

Every layout keeps its own default of `size_normalization`: `"total"` for the centroid, packing and flow-density
layouts, so that the symbols cover the boundary and are moved from their points as far as is needed to remove the
overlap, and `"max"` for the tiles layout. The controls of the absolute size are:

- `size_normalization="max"` gives the largest symbol the area of the boundary divided by the number of points. The
  symbols are smaller and stay closer to their points.
- With `"max"`, `size_max_value` sets the value that has the largest symbol; a value above the maximum of the data
  gives smaller symbols. With `"total"` the sizes are rescaled to the boundary, so it changes no size.
- `size_scale` (`"sqrt"`, `"linear"`, `"log"`) sets how the values map to relative sizes.
- `tile_scale` of the tiles layout multiplies the area of a tile and of its symbol.
- `result.style(scale=0.8)` draws every symbol at 0.8 of its size without moving it.
