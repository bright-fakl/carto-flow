# Draw Cartograms on a Globe

[`plot_globe`][carto_flow.globe.plot_globe] draws any carto-flow result, or any GeoDataFrame, as a globe seen from far
away. It converts the coordinates to longitude and latitude, cuts off the far side, and does not draw the cuts of
polygons at longitude 180 as borders.

```python
from carto_flow import MorphOptions, create_flow_cartogram, plot_globe
from carto_flow.data import load_world

world = load_world()
cartogram = create_flow_cartogram(world, "pop_est", options=MorphOptions(domain="sphere", grid=512))

plot_globe(cartogram, "pop_est", view=(20, 10))
```

- `facecolor` (the second argument) is a column, a color or one number per region, as in the other plot functions. For
  a flow cartogram, `"errors_pct"` and `"density"` work too.
- `view` is the longitude and latitude at the center. Without it, the view faces the middle of the data.
- The color scale comes from all regions, so it stays the same when the view changes.

## A globe that turns

[`to_globe_html`][carto_flow.globe_html.to_globe_html] makes one HTML file with a globe that turns by dragging, zooms with
the wheel and shows the values of a region on pointing at it. A notebook shows it inline.

```python
from carto_flow import to_globe_html

to_globe_html(cartogram, "globe.html", "pop_est", norm="log", title="Population", tooltip=["name", "pop_est"])
```

The data is in the file. The d3 library is loaded from `cdn.jsdelivr.net`, so showing the page needs network access.

## Which results can be drawn

The data needs a coordinate system. A projected result is converted with
[`to_lonlat`][carto_flow.geo_utils.to_lonlat], which keeps areas, so compute it in an equal-area projection.

**One continent or country.** Every cartogram type works: project the data to a Lambert azimuthal equal-area
projection centered on it, compute, and draw the result. `equal_area_crs("laea", data=...)` finds the center.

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

**The whole earth, compacted.** `local_equal_area=True` compacts each landmass in its own equal-area projection, so
every region keeps its area on the earth, and the result is in longitude and latitude.

```python
compacted_world = compact_coverage(load_world(), local_equal_area=True)

plot_globe(compacted_world, "#9ecae1", view=(20, 10))
```

**The whole earth with Voronoi cells.** `backend=SphereBackend()` computes the cells on the sphere: they reach across
longitude 180 and the poles, and their boundaries are great-circle arcs. With the default `boundary="union"` they are
clipped to the land, with `boundary="bbox"` they cover the whole earth.

```python
from carto_flow.voronoi_cartogram import SphereBackend, create_voronoi_cartogram

cells = create_voronoi_cartogram(load_world(), weights="pop_est", backend=SphereBackend())

plot_globe(cells, "pop_est", view=(90, 25))
```

**The whole earth.** The flow cartogram uses `MorphOptions(domain="sphere")`; the noncontiguous cartogram, partitions
and dot density maps use `local_equal_area=True` (see [Cartograms for Global Data](global-data.md)). Symbol cartograms
of the whole earth can move shapes off the map, and then `plot_globe` raises a `ValueError`.

## Layers

A second call on the same axes draws on the same globe, above everything drawn before, borders included. For example,
dots over the regions:

```python
from carto_flow.proportional_cartogram import generate_dot_density

dots = generate_dot_density(world, "pop_est", n_dots=2000, local_equal_area=True)

globe = plot_globe(world, "#d9d9d9", view=(100, 30))
plot_globe(dots, "crimson", ax=globe.ax, markersize=1)
```

For partitions, select the geometry column to draw, for example `parts.set_geometry("geometry_share")`.
