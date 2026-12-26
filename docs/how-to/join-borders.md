# Join the Borders of Neighbors

Polygons of neighbors often store their common border twice, with points that differ slightly. The result is narrow gaps
and overlaps, and methods that rely on shared points treat such neighbors as separate.
`carto_flow.geo_utils.join_borders` makes the copies one, within a distance that you choose.

```python
import geopandas as gpd
from shapely.geometry import Polygon, box

from carto_flow.geo_utils import join_borders, validate_geometries

gdf = gpd.GeoDataFrame(
    {"name": ["a", "b"]},
    geometry=[box(0, 0, 1000, 1000), Polygon([(1020, 0), (2000, 0), (2000, 1000), (990, 1000), (1030, 500)])],
    crs="EPSG:5070",
)
print(validate_geometries(gdf, coverage=True).warnings)  # the two do not match

joined = join_borders(gdf, tolerance=50)  # meters
print(validate_geometries(joined, coverage=True).warnings)  # ()
```

## Choosing the tolerance

| Coordinate system of the input | Computed | Unit of `tolerance` |
|---|---|---|
| longitude and latitude (geographic) | on the globe | meters |
| projected | in the plane | units of the projection, usually meters |
| none | in the plane | units of the coordinates |

Choose a distance a little larger than the largest difference between two copies of a border, and well below the size of
the smallest detail that has to stay. Run `validate_geometries(..., coverage=True)` on the result: it names the rows
that still do not match.

## What changes

- Near points of two neighbors become one, halfway between them, and a point of one neighbor that lies on the border of
  the other is inserted there.
- A ring that does not take part keeps its coordinates exactly, and a row without such a change keeps its geometry. The
  rows, the index, the columns and the coordinate system stay.
- Coastlines are not simplified, and borders that match already stay as they are.

## Limits

- A gap or a strait between two regions that is narrower than the tolerance is closed, also a real one.
- A part, a hole or a whole region that is narrower than the tolerance can disappear; a region that disappears gets an
  empty polygon and a warning.
- Overlaps and gaps wider than the tolerance stay.
- A tolerance larger than needed can make the result worse: with one that is large compared with the distance between the
  points of the outlines, holes can open at the closed end of an inlet, and borders can cross and not match.
- On the globe, the edge between two points is the shortest path. A long edge of one neighbor that follows a parallel
  lies far from the points that the other neighbor has along the parallel; add points with `shapely.segmentize` first.

## Which methods join borders themselves

Methods that keep the vertices of the input, such as the flow cartogram, do not join borders: call `join_borders` before
them where the input needs it.

Two methods join borders themselves, with a very small tolerance that removes differences from rounding:

- `compact_coverage` in the plane: two ten-millionths of the larger side of the bounding box of the map (0.9 m for a map
  4500 km wide);
- `compact_coverage` on the globe: 1 m;
- a Voronoi cartogram on the globe: 1 mm, between its cells, in the borders that it passes on to a following step. The
  polygons of the result are not changed.

Larger differences in the input of the compaction stay; remove them with `join_borders` before it.
