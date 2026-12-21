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

A layout that needs polygons declares which, with its class attribute `point_shapes`. The option `point_shapes` of
`create_symbol_cartogram` and `create_layout` overrides it, for the values the layout accepts
(`Layout.point_shapes_accepted`).

| value    | polygon of a point                                                         |
| -------- | -------------------------------------------------------------------------- |
| `"none"` | no polygon                                                                 |
| `"disk"` | a disk centered on the point, with the area of the symbols of the point    |
| `"cell"` | the part of the boundary that is closer to the point than to any other     |

The centroid, packing and flow-density layouts use `"none"`. The tiles layout divides polygons into tiles and uses
`"cell"` by default; `point_shapes="disk"` gives each point a disk around itself. Its tile size is the area of the
boundary divided by the number of tiles in both cases.

```python
cartogram = create_symbol_cartogram(
    stations, "riders", layout="tiles", boundary=country, point_shapes="disk"
)
```

## Symbol size

The symbols fill the boundary with the default `size_normalization="total"`, so they are moved from their points as far
as is needed to remove the overlap. For smaller symbols that stay near their points:

- `size_normalization="max"` gives the largest symbol the area of the boundary divided by the number of points.
- With `"max"`, `size_max_value` sets the value that has the largest symbol; a value above the maximum of the data
  gives smaller symbols. With `"total"` the sizes are rescaled to the boundary, so it changes no size.
- `result.style(scale=0.8)` draws every symbol at 0.8 of its size without moving it.
